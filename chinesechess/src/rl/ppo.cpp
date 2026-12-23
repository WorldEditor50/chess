#include "ppo.h"
#include "bc.h"          /* 行为克隆的口径层: targetCoveredByLegal (BC 的"目标落空"闸门) */
#include "layer.h"
#include "loss.h"
/*
   [2026-12] 真 PPO 的裁剪代理梯度 (稀疏合法列口径)。与 rlcore 的稠密版
   `RL::ppoPolicyGrad` (alg/selfplay.h) 同语义、不同布局 —— 两者由
   `test_policy_objective` 逐位比钉住 (防"两份实现漂移")。
   分家评估: chinesechess/docs/ppo_vs_distill_split_2026_12.md
*/
#include "loss/policy_objective.h"
#include <cstdio>

#include "sparse_moe.hpp"

#if defined(CHESS_ENABLE_OPENCL)
/* GPU 学习路径（opt-in）。宏由 CMake 在 CHESS_ENABLE_OPENCL=ON 时给 RL_CORE 加上。 */
#include "rl/gpu/block.hpp"
#include "rl/gpu/mlp.hpp"
#include "rl/gpu/ppo.hpp"
#endif

namespace {

/*
   初始化缩放 (与 sacazagent.cpp 的 scaleLayerInit 同一套依据, 数值见 ppo.h)。

   `iFcLayer` 的构造函数把权重初始化成 U(-1,1); d 维输入下 pre-activation 的标准差
   约 sqrt(d/3)。局面的平面编码里每行只有十几个 1、其余全是 0, 所以实际方差比这小,
   但 d=1440 时仍有 ~20 的量级 —— Tanh 直接饱和, 梯度接近 0, 网络看起来"能跑但不学"。
   这里按 1/sqrt(fan_in) 再缩放一遍, 把 pre-activation 的标准差拉回 ~0.6。

   只缩普通的 iFcLayer: 稀疏 MoE 层不是 iFcLayer (dynamic_cast 返回 nullptr), 它的
   专家权重已经在 SparseMoE 构造函数里用 scaleExpertInit 缩过了 —— 若在这里再缩一次,
   同一个层的初始化标准差会被压两遍。
*/
void scaleLayerInit(RL::Net &net)
{
    for (std::size_t i = 0; i < net.size(); i++) {
        RL::iFcLayer *fc = dynamic_cast<RL::iFcLayer*>(net[i]);
        if (fc == nullptr) {
            continue;
        }
        const float fanIn = (float)(fc->inputDim > 1 ? fc->inputDim : 1);
        const float s = 1.0f / std::sqrt(fanIn);
        for (std::size_t k = 0; k < fc->w.numel(); k++) {
            fc->w[k] *= s;
        }
        for (std::size_t k = 0; k < fc->b.numel(); k++) {
            fc->b[k] *= s;
        }
    }
}

/* 网络里所有的稀疏 MoE 层 */
std::vector<RL::ISparseMoE*> sparseMoeLayers(RL::Net &net)
{
    std::vector<RL::ISparseMoE*> out;
    for (std::size_t i = 0; i < net.size(); i++) {
        RL::ISparseMoE *m = dynamic_cast<RL::ISparseMoE*>(net[i]);
        if (m != nullptr) {
            out.push_back(m);
        }
    }
    return out;
}

/* [2026-10 第五轮] 网络里所有"带 token 级 MoE"的层 (目前只有 SeqTokenMoe 骨干的 seq trunk) */
std::vector<RL::iLayer*> tokenMoeLayers(RL::Net &net)
{
    std::vector<RL::iLayer*> out;
    for (std::size_t i = 0; i < net.size(); i++) {
        RL::iLayer *l = net[i];
        if (l != nullptr && l->hasTokenMoE()) {
            out.push_back(l);
        }
    }
    return out;
}

/*
   按骨干造那一层稀疏 MoE (actor 与 critic 各一份)。

   为什么必须是这样一个工厂而不是"构造 PPO 时选一次类型": 专家类型与 (E, top-k) 都是
   **模板参数**, 而 PPO 的其余部分 (损失/优化器/存盘/诊断) 完全不需要知道专家是什么 ——
   它只通过 `ISparseMoE` 接口用它 (负载均衡辅助损失、专家使用直方图、读写权重都由虚函数
   分派)。所以"两种骨干"的差别**只在这一个函数里**, 复制整个 ppo.cpp 才是真正的风险。

   注意 withGrad 要透传: 多线程分身训练的 worker 用 withGrad=false (不分配梯度缓冲,
   内存与构造时间约 1/4), 而这条路径必须在两种骨干下都能用。
*/
std::shared_ptr<RL::iLayer> makeMoeLayer(int stateDim, bool withGrad, int expertHidden,
                                         RL::PPO::Backbone backbone,
                                         int convBlocks, bool convCoordPlanes)
{
    /*
       [2026-10-17 用户口径] **无 MoE 的深卷积主干**: 直接把 `ConvResNetExpert` 当一层
       返回 —— 它就是 `iLayer`, 所以这条路径连"门控/专家集合/负载均衡"都不存在,
       后面的 `Tanh(h)` 与输出头与其它骨干**逐字相同**。
       为什么可以这么写: 工厂的返回类型本来就是 `shared_ptr<iLayer>`, MoE 只是其中一种
       实现; "骨干差异只在这一个函数里" 这条纪律因此仍然成立 (见函数上方的注释)。
       两块参数:
         * `expertHidden` 在这里是**通道数** (与 ConvExperts 同语义, 默认 32);
         * `convBlocks` 是**残差块数** (0 = PPO_CONV_DENSE_BLOCKS = 6, 比 ConvExperts 的 4 深);
         * `convCoordPlanes` = 是否拼 23 通道 (true) 还是 19 通道 (false)。
    */
    if (backbone == RL::PPO::Backbone::ConvDense) {
        const int ch = (expertHidden > 0) ? expertHidden : RL::PPO_CONV_CHANNELS;
        const int blk = (convBlocks > 0) ? convBlocks : RL::PPO::PPO_CONV_DENSE_BLOCKS;
        /* [2026-12-20 R14] 空间注意力走同一个解析口（per-agent 优先，环境变量兜底） */
        return std::make_shared<RL::ConvResNetExpert>(stateDim, ch, blk, withGrad,
                                                      convCoordPlanes,
                                                      RL::resolveConvSpatialAttn());
    }
    if (backbone == RL::PPO::Backbone::MlpExperts) {
        return std::make_shared<RL::SparseMoE<RL::MlpExpert,
                                              RL::PPO_MOE_MLP_EXPERTS,
                                              RL::PPO_MOE_MLP_TOPK> >(
            stateDim, withGrad, expertHidden);
    }
    if (backbone == RL::PPO::Backbone::LayerExperts) {
        /* [2026-10] 无 MHA 的廉价专家 (d -> d 单层 FC + GELU)。
           `expertHidden` 对它无意义 (ExpertFactory<Layer<Fn>> 会忽略它), 与 TB 专家同。 */
        return std::make_shared<RL::SparseMoE<RL::PPOLayerExpert,
                                              RL::PPO_MOE_LAYER_EXPERTS,
                                              RL::PPO_MOE_LAYER_TOPK> >(
            stateDim, withGrad, expertHidden);
    }
    if (backbone == RL::PPO::Backbone::SeqExperts) {
        /* [2026-10] 真正的序列 Transformer 专家。**这里 expertHidden 是 token 宽度**
           (与 MlpExpert 用 hidden 的口径一致) —— 默认 64。
           注意 stateDim 必须能被 PPO_SEQ_LEN 整除 (1710 = 19 × 90 ✓); 不整除时
           专家构造函数会响亮失败 (见 seq_transformer.hpp 顶部)。 */
        return std::make_shared<RL::SparseMoE<RL::PPOSeqExpert,
                                              RL::PPO_MOE_SEQ_EXPERTS,
                                              RL::PPO_MOE_SEQ_TOPK> >(
            stateDim, withGrad, expertHidden);
    }
    if (backbone == RL::PPO::Backbone::ConvExperts) {
        /* [2026-10 第三轮] conv2d + ResNet 专家 (把 19x10x9 的棋盘当图像看)。
           这里 `expertHidden` 是**通道数** (默认 32; 4 个残差块由编译期常量给)。
           同样要求 stateDim 能被 90 整除 (1710 = 19 × 90 ✓); 不整除时构造函数
           响亮失败 (见 conv_resnet.hpp 顶部)。 */
        return std::make_shared<RL::SparseMoE<RL::PPOConvExpert,
                                              RL::PPO_MOE_CONV_EXPERTS,
                                              RL::PPO_MOE_CONV_TOPK> >(
            stateDim, withGrad, expertHidden);
    }
    return std::make_shared<RL::SparseMoE<RL::PPOExpert,
                                          RL::PPO_MOE_EXPERTS,
                                          RL::PPO_MOE_TOPK> >(
        stateDim, withGrad, expertHidden);
}

} // namespace

/*
 * [2026-12 三层判据の L2] 注入动作空间 —— 用 rlcore 的 `iActionSpace` 表达"动作维度"，
 * 而不是让每个调用点各自硬编码 8100。
 *
 * 校验口径（响亮失败，不静默降级）：
 *   * `space == nullptr` ⇒ 退回"未注入"状态（默认口径，与改动前逐位相同）；
 *   * `space->actionDim() != actionDim` ⇒ **抛 std::invalid_argument**，并把两边的数
 *     都写进消息 —— "维度和网络对不上"是最典型的"算出一堆看起来合理的数字"的来源；
 *   * 拒绝时**不改动**任何状态（成员保持原值）。
 * 指针不接管所有权：调用方保证它比本对象活得久（通常是函数内 static 或 agent 成员）。
 */
void RL::PPO::setActionSpace(const RL::actions::iActionSpace *space)
{
    if (space == nullptr) {
        actionSpacePtr = nullptr;
        return;
    }
    if (space->actionDim() != actionDim) {
        throw std::invalid_argument(
            std::string("RL::PPO::setActionSpace: 动作空间 \"") + space->name() + "\" 的维度 " +
            std::to_string(space->actionDim()) + " 与网络的 actionDim " +
            std::to_string(actionDim) + " 不一致");
    }
    actionSpacePtr = space;
}

const char *RL::PPO::backboneName(Backbone b)
{
    switch (b) {
    case Backbone::TbExperts:    return "稀疏MoE(TB专家)";
    case Backbone::MlpExperts:   return "稀疏MoE(MLP专家)";
    case Backbone::LayerExperts: return "稀疏MoE(廉价专家,无MHA)";
    case Backbone::SeqExperts:   return "稀疏MoE(序列Transformer专家)";
    case Backbone::ConvExperts:  return "稀疏MoE(conv2d+ResNet专家)";
    case Backbone::ConvDense:    return "conv2d+ResNet 主干 (无 MoE, 深)";
    case Backbone::ConvThenSeq:  return "conv2d+ResNet 提特征 -> 序列Transformer";
    case Backbone::SeqThenMlpExperts:
        return "序列Transformer提特征+全局摘要适配 -> 稀疏MoE(MLP专家)";
    case Backbone::SeqTokenMoe:
        return "序列Transformer(token级MoE: 每格各自路由专家)";
    case Backbone::SeqPlain:
        return "序列Transformer 主干 (单 trunk, 共享 FFN, 无路由)";
    case Backbone::SeqTokenMoeShared:
        return "序列Transformer(token级MoE) + **共享trunk**(actor/critic 一份骨干)";
    case Backbone::SeqLoop:
        return "序列Transformer 主干 (单块循环×K, 权重共享; 循环深度)";
    }
    return "?";
}

/* 工具/测试用的稳定短名 (与界面显示名分开: 前者进命令行与文件名, 后者进面板) */
const char *RL::PPO::backboneKey(Backbone b)
{
    switch (b) {
    case Backbone::TbExperts:    return "tb";
    case Backbone::MlpExperts:   return "mlp";
    case Backbone::LayerExperts: return "layer";
    case Backbone::SeqExperts:   return "seq";
    case Backbone::ConvExperts:  return "conv";
    case Backbone::ConvDense:    return "conv-dense";
    case Backbone::ConvThenSeq:  return "conv-seq";
    case Backbone::SeqThenMlpExperts: return "seq-mlp";
    case Backbone::SeqTokenMoe:       return "tok-moe";
    case Backbone::SeqPlain:          return "seq-plain";
    case Backbone::SeqTokenMoeShared: return "tok-moe-shared";
    case Backbone::SeqLoop:           return "seq-loop";
    }
    return "?";
}

bool RL::PPO::parseBackbone(const char *s, Backbone &out)
{
    if (s == nullptr) { return false; }
    std::string v(s);
    for (std::size_t i = 0; i < v.size(); i++) {
        v[i] = (char)std::tolower((unsigned char)v[i]);
    }
    if (v == "tb" || v == "tb-experts" || v == "transformer") { out = Backbone::TbExperts; return true; }
    if (v == "mlp" || v == "mlp-experts")                     { out = Backbone::MlpExperts; return true; }
    if (v == "layer" || v == "layer-experts" || v == "cheap" || v == "ffn") {
        out = Backbone::LayerExperts; return true;
    }
    if (v == "seq" || v == "seq-transformer" || v == "real-transformer" || v == "seqtr") {
        out = Backbone::SeqExperts; return true;
    }
    if (v == "conv" || v == "conv-resnet" || v == "resnet" || v == "cnn") {
        out = Backbone::ConvExperts; return true;
    }
    /* [2026-10-17] 无 MoE 的深卷积主干 (与上面 conv 那条**不同**: 那条是 MoE 专家) */
    if (v == "conv-dense" || v == "convdense" || v == "conv-plain" || v == "cnn-dense") {
        out = Backbone::ConvDense; return true;
    }
    /* [2026-10-17] conv+ResNet 提特征 -> 序列 Transformer (两层串联, 见 ppo.h 的说明) */
    if (v == "conv-seq" || v == "convseq" || v == "conv-then-seq") {
        out = Backbone::ConvThenSeq; return true;
    }
    /* [2026-10 第五轮] 序列 Transformer 提特征 + 全局摘要适配 -> 稀疏 MoE (MLP 专家) */
    if (v == "seq-mlp" || v == "seqmlp" || v == "seq-then-mlp" || v == "seqadap") {
        out = Backbone::SeqThenMlpExperts; return true;
    }
    /* [2026-10 第五轮] token 级 MoE (每格各自选专家, FFN 被替换; 见 token_moe.hpp) */
    if (v == "tok-moe" || v == "tokmoe" || v == "token-moe" || v == "tokenmoe") {
        out = Backbone::SeqTokenMoe; return true;
    }
    /* [2026-10 第五轮 · 下一步实验] 单 trunk + 共享 FFN, 无路由 (对照臂; 见 ppo.h) */
    if (v == "seq-plain" || v == "seqplain" || v == "seq-plain-ffn" || v == "plain-seq") {
        out = Backbone::SeqPlain; return true;
    }
    /* [2026-11 O17] token-MoE + **actor/critic 共享 trunk** (新类 SharedTrunkNet) */
    if (v == "tok-moe-shared" || v == "tokmoeshared" || v == "token-moe-shared" ||
        v == "shared" || v == "shared-trunk") {
        out = Backbone::SeqTokenMoeShared; return true;
    }
    /* [2026-12] 循环深度骨干 (1 块应用 loopK 次, 权重共享; 见 chinesechess/docs/loop_transformer_agent_2026_12.md) */
    if (v == "seq-loop" || v == "seqloop" || v == "loop" || v == "loop-transformer") {
        out = Backbone::SeqLoop; return true;
    }
    return false;
}

/* [2026-11 O17] 头的接法: 目前只有 token-MoE 共享那一支是 Shared, 其余全部 Separate */
RL::PPO::Heads RL::PPO::headsOf(Backbone b)
{
    return (b == Backbone::SeqTokenMoeShared) ? Heads::Shared : Heads::Separate;
}

const char *RL::PPO::headsName(Heads h)
{
    switch (h) {
    case Heads::Separate: return "独立骨干+各自头 (Separate)";
    case Heads::Shared:   return "共享骨干+两个头 (Shared)";
    }
    return "?";
}

RL::PPO::PPO(int stateDim_, int hiddenDim, int actionDim_,
             int expertHidden_, float moeAuxCoef_, bool withGrad,
             Backbone backbone_, int convBlocks_, bool convCoordPlanes_,
             int seqTokDim_, bool seqAdaptive_,
             int tokenMoeE_, int tokenMoeK_, bool tokenMoeLastOnly_,
             float tokenMoeAuxCoef_,
             bool hierPolicy__, bool thinkingHead__, bool boundedCriticHead__,
             int loopK__, bool auxOppHead__, bool auxEvalHead__, bool auxDangerHead__,
             bool auxTermEvalHead__, bool auxTacticsHead__, bool auxEndHead__,
             int convSpatialAttn__)
    :stateDim(stateDim_), actionDim(actionDim_),
     expertHidden(expertHidden_ > 0 ? expertHidden_ : 64),
     backbone(backbone_),
     convBlocks(convBlocks_), convCoordPlanes(convCoordPlanes_),
     seqTokDim(seqTokDim_), seqAdaptive(seqAdaptive_),
     tokenMoeE(tokenMoeE_), tokenMoeK(tokenMoeK_),
     tokenMoeLastOnly(tokenMoeLastOnly_), tokenMoeAuxCoef(tokenMoeAuxCoef_),
     hierPolicy_(hierPolicy__), thinkingHead_(thinkingHead__),
     boundedCriticHead(boundedCriticHead__),
     loopK(loopK__), convSpatialAttn(convSpatialAttn__),
     auxOppHead_(auxOppHead__), auxEvalHead_(auxEvalHead__),
     auxTermEvalHead_(auxTermEvalHead__), auxDangerHead_(auxDangerHead__),
     auxTacticsHead_(auxTacticsHead__), auxEndHead_(auxEndHead__),
     gamma(0.99f), exploringRate(1.0f),
     moeAuxCoef(moeAuxCoef_), learningSteps(0)
{
    /*
       Actor: state -> SparseMoE(E, top-k, 专家 = PPOExpert) -> Tanh(hidden) -> Softmax(actionDim)

       稀疏 MoE 层是"同维进出"的 (专家的输入输出必须同维才能做门控加权和), 所以后面
       必须再接一层普通层把 stateDim 压到 hiddenDim, 再进输出头。

       2026-09 第二次改版: 专家 = TransformerBlock<16,360> (原来是 MlpExpert) ——
       容量 2.15 M -> 38.0 M 参数, 代价是前向 0.139 -> 3.59 ms/次; 结构参数与
       理由 (含"为什么专家数同时从 8 降到 4") 见 ppo.h 顶部那一段。

       2026-09 第三次 (本工程扩展): 那条 MlpExpert 骨干**没有被删掉**, 而是变成
       `Backbone::MlpExperts` 这个可选项 (由界面上的 AGENT_PPOMCTS_MLP 使用) ——
       两种骨干共用这一份 PPO 实现 (搜索/训练/存盘/诊断全一样), 于是可以直接对弈
       比较。**默认值仍是 TbExperts**, 所以既有调用方的行为逐位不变。
       两种专家**结构不同 ⇒ paramCount 不同**, 而权重文件带"元素总数 == paramCount"
       的结构指纹, 所以交叉载入会当场失败, 不会静默串权重。

       expertHidden 只对 MlpExpert 有意义 (ExpertFactory 对 TransformerBlock 会忽略它),
       签名保留是为了不动一圈调用方 (PPOMCTSAgent / 测试 / bench)。

       withGrad=false 时每个 iFcLayer **不分配** g/v/m 三份梯度缓冲 —— 参数量不变,
       但内存和构造时间都降到约 1/4。多线程分身训练里 worker 只做搜索、不做反向,
       所以它的网络应该是这个形态 (N 个 worker 省下的内存很可观: TB 专家下
       worker 从 ~600 MB 降到 ~150 MB)。
    */
    /*
       [2026-10-17] 骨干入链的**唯一一处**: 绝大多数骨干是"一层" (MoE 或单个 conv 主干),
       而 `ConvThenSeq` 是"两层串联" (conv 提特征 -> 序列注意力)。写成 lambda 是为了让
       actor 与 critic 两条链**不可能**分叉 —— 这个函数里"两份形状必须一致"是硬约束
       (worker/copyTo/权重往返都依赖它)。
       ConvThenSeq 的两个量: conv 通道数固定 `RL::PPO_CONV_CHANNELS`(32),
       序列的 token 宽度取 `expertHidden` (与 SeqExperts 骨干同语义)。
    */
    /*
       [2026-12-20 R14] 空间注意力在这里变成 **per-agent**：把构造参数压进 override 槽，
       本构造函数内建出来的所有 conv 层（ConvExperts 的专家 / ConvDense / ConvThenSeq）
       都读同一个 `resolveConvSpatialAttn()`，构造结束（RAII）即恢复 ⇒ 同一进程里
       "开注意力的 agent"与"不带的 agent"可以共存（配对头对头才做得了）。
       `convSpatialAttn == -1` 时这个 scope 什么都不改 ⇒ 旧的 `CHESS_CONV_SPATIAL_ATTN`
       环境变量口径逐字保留。
    */
    const ConvSpatialAttnScope attnScope(convSpatialAttn);
    /* 记下这一支**实际生效**的取值（只有 conv 系骨干会读它；其它骨干恒 false） */
    convSpatialAttnOn_ = (backbone == Backbone::ConvExperts ||
                          backbone == Backbone::ConvDense ||
                          backbone == Backbone::ConvThenSeq)
                             ? resolveConvSpatialAttn()
                             : false;
    auto pushBackbone = [&](Net::Layers &L) {
        if (backbone == Backbone::ConvThenSeq) {
            const int blocks = (convBlocks > 0) ? convBlocks : PPO_CONV_DENSE_BLOCKS;
            L.push_back(std::make_shared<RL::ConvResNetExpert>(
                stateDim, RL::PPO_CONV_CHANNELS, blocks, withGrad, convCoordPlanes,
                resolveConvSpatialAttn()));
            L.push_back(std::make_shared<RL::PPOSeqExpert>(stateDim, expertHidden, withGrad));
            return;
        }
        if (backbone == Backbone::SeqThenMlpExperts) {
            /*
               [2026-10 第五轮] "序列 Transformer 提特征 -> 全局摘要适配 -> 稀疏 MoE
               (MLP 专家)"。与 ConvThenSeq 同一种做法: **不写复合层**, 只往链里按顺序
               放三个已验证的层 ——
                 ① seq trunk (token 宽度 = seqTokDim, 默认回落 expertHidden);
                 ② SeqSummaryAdapter (可关: seqAdaptive=false 就是纯 seq -> MoE 对照臂);
                 ③ SparseMoE<MlpExpert, E=8, top-2> (专家宽度 = expertHidden)。
               actor/critic 两条链由 pushBackbone 统一建, 所以形状**不可能**分叉
               (worker / 权重往返 / paramCount 都依赖它)。
            */
            const int tok = (seqTokDim > 0) ? seqTokDim : expertHidden;
            L.push_back(std::make_shared<RL::PPOSeqExpert>(stateDim, tok, withGrad));
            if (seqAdaptive) {
                L.push_back(std::make_shared<RL::SeqSummaryAdapter>(stateDim, withGrad));
            }
            L.push_back(std::make_shared<RL::SparseMoE<RL::MlpExpert,
                                                      RL::PPO_MOE_MLP_EXPERTS,
                                                      RL::PPO_MOE_MLP_TOPK> >(
                stateDim, withGrad, expertHidden));
            return;
        }
        if (backbone == Backbone::SeqTokenMoe || backbone == Backbone::SeqTokenMoeShared) {
            /*
               [2026-10 第五轮] token 级 MoE 骨干 (`chinesechess/docs/token_moe_design.md`)。
               链里只有**一层**: seq trunk —— 但它的 FFN 已经被换成了"每个 token 各自
               top-k 路由的 E 个小 FFN"(token_moe.hpp)。开关在**构造之后**调用
               `enableTokenMoE(E, K, lastOnly)`, 因为 E/K 是运行时量 (不是模板参数)。
               actor/critic 两条链由 pushBackbone 统一建 ⇒ 形状/路由开关不可能分叉。
            */
            const int tok = (seqTokDim > 0) ? seqTokDim : expertHidden;
            std::shared_ptr<RL::PPOSeqExpert> seq =
                std::make_shared<RL::PPOSeqExpert>(stateDim, tok, withGrad);
            if (!seq->enableTokenMoE(tokenMoeE, tokenMoeK, tokenMoeLastOnly)) {
                std::fprintf(stderr,
                             "[PPO] 非法 token-MoE 配置 E=%d K=%d (要求 E>0, 1<=K<=E)\n",
                             tokenMoeE, tokenMoeK);
                std::fflush(stderr);
                std::abort();
            }
            seq->tokenMoeSetAuxCoef(tokenMoeAuxCoef);
            L.push_back(seq);
            return;
        }
        if (backbone == Backbone::SeqPlain) {
            /*
               [2026-10 第五轮 · 下一步实验] **单 trunk + 共享 FFN, 无路由**。
               链里只有一层 `PPOSeqExpert` (它本身就是"序列 Transformer + 共享 FFN"),
               于是它与 `SeqTokenMoe` 构成"每格路由 vs 不路由、算力相同"的单变量对照,
               与 `SeqExperts` 构成"棋盘级路由 vs 无路由"的对照。没有新数值路径。
            */
            const int tok = (seqTokDim > 0) ? seqTokDim : expertHidden;
            L.push_back(std::make_shared<RL::PPOSeqExpert>(stateDim, tok, withGrad));
            return;
        }
        if (backbone == Backbone::SeqLoop) {
            /*
               [2026-12] **循环深度骨干**: 1 个块应用 loopK 次 (权重共享), 见
               `chinesechess/docs/loop_transformer_agent_2026_12.md`。每个专家 = `PPOSeqLoopExpert`
               (`SeqTransformerExpert<90,4,1>`) + `enableLoop(loopK)`。
               actor/critic 两条链由 pushBackbone 统一建 ⇒ 形状/循环开关不可能分叉。
               ⚠ `loopK < 1` 时**响亮 abort**: 不静默退化成"每块应用 1 次" ——
                 那样读数会混进 SeqPlain 那一臂。
            */
            const int tok = (seqTokDim > 0) ? seqTokDim : expertHidden;
            if (loopK < 1) {
                std::fprintf(stderr,
                             "[PPO] Backbone::SeqLoop 需要 loopK >= 1 (收到 %d) —— "
                             "请用 --loop-k 显式给出循环深度\n", loopK);
                std::fflush(stderr);
                std::abort();
            }
            std::shared_ptr<RL::SparseMoE<RL::PPOSeqLoopExpert,
                                          RL::PPO_MOE_SEQ_EXPERTS,
                                          RL::PPO_MOE_SEQ_TOPK> > moe =
                std::make_shared<RL::SparseMoE<RL::PPOSeqLoopExpert,
                                               RL::PPO_MOE_SEQ_EXPERTS,
                                               RL::PPO_MOE_SEQ_TOPK> >(stateDim, withGrad, tok);
            for (int i = 0; i < RL::PPO_MOE_SEQ_EXPERTS; i++) {
                if (!moe->experts[i].enableLoop(loopK)) {
                    std::fprintf(stderr,
                                 "[PPO] SeqLoop 的 enableLoop(%d) 被拒 (与 token-MoE 互斥)\n",
                                 loopK);
                    std::fflush(stderr);
                    std::abort();
                }
            }
            L.push_back(moe);
            return;
        }
        L.push_back(makeMoeLayer(stateDim, withGrad, expertHidden, backbone,
                                 convBlocks, convCoordPlanes));
    };

    /*
       ================================================================
        [2026-11 O17] **共享 trunk** 的分支 (只有 SeqTokenMoeShared 走这里)
       ================================================================
       三段层怎么切 (与 `SharedTrunkNet` 文件头 §1 同一口径):
          trunk       = [骨干层] + Tanh(hiddenDim)        ← 唯一的骨干
          policyHead  = Softmax(hiddenDim -> actionDim)   ← 单层
          valueHead   = Linear(hiddenDim -> 1)            ← 单层
       分离口径的两条链**逐层相同**, 只是骨干被建了两份 —— 于是"共享 vs 分离"真的只差
       "骨干有几份", 这正是这支对照臂要回答的问题。

       视图 (actorP / critic) 在这里**必须**由同一批层对象拼出来 (`Net(Layers)` 是
       共享 shared_ptr 的容器): 这样 `action()` / `actionMasked()` / `value()` /
       BC 的 `actorP.backward()` 这些"只碰一张网"的路径一行都不用改。
       反过来, 凡是**两份损失都会碰骨干**的路径 (accumulateGrad / accumulateGradSparse
       / applyGradients / save+load) 都必须显式分支到 `sharedTrunk_` —— 否则骨干会被
       反向/更新两次, 那等于把学习率乘 2 (不是"多算一次", 是**错**)。

       `scaleLayerInit` 三段各调一次: 分离口径下也是"每条链各调一次", 所以初始化口径
       与逐层相同的两个头**完全一致** (同一套 Random 抽样顺序, 同一批层类型)。
    */
    if (headsOf(backbone) == Heads::Shared) {
        Net::Layers backboneL;
        pushBackbone(backboneL);

        Net::Layers trunkL = backboneL;
        trunkL.push_back(Layer<Tanh>::_(stateDim, hiddenDim, true, withGrad));

        Net::Layers policyL;
        policyL.push_back(Layer<Softmax>::_(hiddenDim, actionDim, true, withGrad));

        Net::Layers valueL;
        /*
           [2026-11 M2c] 有界头: 同为 hidden -> 1 的一层, 只把激活从 Linear 换成 Tanh
           ⇒ 形状/参数量完全一致 (旧权重能装进来), 但输出被结构性限制在 (-1, 1)。
           默认 `boundedCriticHead=false` ⇒ 与改动前**逐位相同**。
        */
        if (boundedCriticHead) {
            valueL.push_back(Layer<Tanh>::_(hiddenDim, 1, true, withGrad));
        } else {
            valueL.push_back(Layer<Linear>::_(hiddenDim, 1, true, withGrad));
        }

        /*
           [2026-11 C4/C5] 两个**可选**小头 (只有共享口径才建; 默认都不建 ⇒ 与
           只做 O17 时的网逐位相同)。
             from 头  : h -> 90 (from 方格的 softmax), 与策略头**并列** —— 它提供
                        π(from) 那一级的参数与监督信号 (见 shared_trunk.hpp 的推导);
             思考头   : h -> 2 (线性, 输出再夹到 (0,1)), 只当**搜索控制信号**。
           两者的输入都是**同一个 h**, 所以它们的边际成本只是"两次小矩阵乘"。
        */
        Net::Layers fromL;
        if (hierPolicy_ && headsOf(backbone) == Heads::Shared) {
            /* from 方格的个数 = 动作空间的平方根 (90 x 90 = 8100)。
               这里**响亮失败**而不是自动猜: 一旦动作空间不是完全平方数, "分层"就
               没有定义, 猜一个数会得到静默错误的归一化。 */
            int cells = 0;
            for (int c = 1; c * c <= actionDim; c++) {
                if (c * c == actionDim) { cells = c; }
            }
            if (cells <= 0) {
                std::fprintf(stderr, "[PPO] hierPolicy 需要 actionDim 是完全平方数 "
                                     "(from x to), 但 actionDim=%d\n", actionDim);
                std::fflush(stderr);
                std::abort();
            }
            fromL.push_back(Layer<Softmax>::_(hiddenDim, cells, true, withGrad));
        }
        Net::Layers thinkL;
        if (thinkingHead_ && headsOf(backbone) == Heads::Shared) {
            /* 2 个控制信号: [0] 尖锐度 (搜索目标的熵), [1] 决胜度 (|价值目标|) */
            thinkL.push_back(Layer<Linear>::_(hiddenDim, 2, true, withGrad));
        }

        sharedTrunk_.reset(new SharedTrunkNet(trunkL, policyL, valueL, fromL, thinkL));
        if (!sharedTrunk_->valid()) {
            std::fprintf(stderr, "[PPO] 共享 trunk 的三段层有空段 (trunk=%d policy=%d "
                                 "value=%d) —— 拒绝构造半成品\n",
                         (int)trunkL.size(), (int)policyL.size(), (int)valueL.size());
            std::fflush(stderr);
            std::abort();
        }
        scaleLayerInit(sharedTrunk_->trunk);
        scaleLayerInit(sharedTrunk_->policyHead);
        scaleLayerInit(sharedTrunk_->valueHead);
        if (sharedTrunk_->hierEnabled()) { scaleLayerInit(sharedTrunk_->fromHead); }
        if (sharedTrunk_->thinkEnabled()) { scaleLayerInit(sharedTrunk_->thinkHead); }

        /* 视图: 与 sharedTrunk_ 共用层对象 (见上面那段说明) */
        Net::Layers actorView = trunkL;
        actorView.push_back(policyL.back());
        actorP = Net(actorView);

        Net::Layers criticView = trunkL;
        criticView.push_back(valueL.back());
        critic = Net(criticView);
    } else {
        Net::Layers actorLayers;
        pushBackbone(actorLayers);
        actorLayers.push_back(Layer<Tanh>::_(stateDim, hiddenDim, true, withGrad));
        actorLayers.push_back(Layer<Softmax>::_(hiddenDim, actionDim, true, withGrad));
        actorP = Net(actorLayers);

        /* Critic: 同样的骨干 + Linear(1) 标量价值头 ([2026-11 M2c] 可换成 Tanh 有界头) */
        Net::Layers criticLayers;
        pushBackbone(criticLayers);
        criticLayers.push_back(Layer<Tanh>::_(stateDim, hiddenDim, true, withGrad));
        if (boundedCriticHead) {
            criticLayers.push_back(Layer<Tanh>::_(hiddenDim, 1, true, withGrad));
        } else {
            criticLayers.push_back(Layer<Linear>::_(hiddenDim, 1, true, withGrad));
        }
        critic = Net(criticLayers);

        scaleLayerInit(actorP);
        scaleLayerInit(critic);
    }

    /*
       [2026-10 第五轮] token 级 MoE 的均衡开关在这里落地一次 —— 网已经建好, 所以
       "构造参数 -> 实际生效的层"只有这一条路。之后调用方随时可以再改 (幂等)。
    */
    setTokenMoeLossFreeBias(tokenMoeLossFreeBias, tokenMoeLossFreeBiasRate);

    /*
       [2026-12-18 §T5] 辅助头（"站在对方位置思考决策" = 对手决策预测）:
       一层 Linear(h → actionDim), 输入是**策略头之前的那层特征 h**（分离口径 =
       Tanh(stateDim→hiddenDim) 的输出, 共享口径 = trunk 输出）⇒ 与策略头吃同一份特征,
       这才是"辅助任务塑造表示"的前提（自带独立 trunk 的辅助头对主策略毫无作用）。
       宽度从**策略头自己的 inputDim** 读（不是直接信 hiddenDim 参数）: 两个口径下
       它们相等, 但读它才是"和策略头同宽"的唯一写法。
       ⚠ 它**不在** actorP/critic 里 ⇒ `paramCount()` 不含它 ⇒ 权重文件格式不变、
         **不存盘**（训练用的头, 训完就丢 —— 这是刻意的, 不是漏了）。
       ⚠ 默认 `auxOppHead=false` ⇒ 连层都不建 ⇒ 任何既有路径逐位不变。
    */
    if (auxOppHead_) {
        RL::iFcLayer *phead = (actorP.size() >= 1)
                                  ? dynamic_cast<RL::iFcLayer *>(actorP[actorP.size() - 1])
                                  : nullptr;
        const int hDim = (phead != nullptr) ? (int)phead->inputDim : hiddenDim;
        Net::Layers auxL;
        auxL.push_back(Layer<Linear>::_(hDim, actionDim, true, withGrad));
        auxOpp_ = Net(auxL);
        scaleLayerInit(auxOpp_);
        std::fprintf(stderr,
                     "[PPO] 辅助头（对手决策预测）已建: h=%d -> %d, %lld 参数"
                     "（训练用、不进权重文件；见 docs/tjong_style_training_2026_12.md §2.3）\n",
                     hDim, actionDim, auxOpp_.paramCount());
        std::fflush(stderr);
    }
    /*
       [2026-12-18 §T5] 另两个辅助头（用户口径: "可以加入棋局局面评估预测、危险棋子预测"）:
         * 局面评估预测: h → 1, **Tanh** 输出 ⇒ 天然落在 (−1,1), 与势能 Φ 同一量纲;
         * 危险棋子预测: h → 91, **Softmax** 输出 (90 个格子 + 1 个"不丢子"类)。
       与上面那个头同一套契约: 吃同一个 h、不进 paramCount、不存盘、默认不建。
    */
    if (auxEvalHead_ || auxDangerHead_ || auxTermEvalHead_ || auxTacticsHead_ || auxEndHead_) {
        RL::iFcLayer *phead = (actorP.size() >= 1)
                                  ? dynamic_cast<RL::iFcLayer *>(actorP[actorP.size() - 1])
                                  : nullptr;
        const int hDim = (phead != nullptr) ? (int)phead->inputDim : hiddenDim;
        if (auxEvalHead_) {
            Net::Layers l;
            l.push_back(Layer<Tanh>::_(hDim, 1, true, withGrad));
            auxEval_ = Net(l);
            scaleLayerInit(auxEval_);
            std::fprintf(stderr,
                         "[PPO] 辅助头（局面评估预测）已建: h=%d -> 1 (Tanh), %lld 参数\n",
                         hDim, auxEval_.paramCount());
        }
        if (auxTermEvalHead_) {
            /* [2026-12-19 §T2] 终局势能预测: 与上面那张同构, 但目标是 Φ(s_N)（未来信息） */
            Net::Layers l;
            l.push_back(Layer<Tanh>::_(hDim, 1, true, withGrad));
            auxTermEval_ = Net(l);
            scaleLayerInit(auxTermEval_);
            std::fprintf(stderr,
                         "[PPO] 辅助头（终局势能预测）已建: h=%d -> 1 (Tanh), %lld 参数\n",
                         hDim, auxTermEval_.paramCount());
        }
        if (auxTacticsHead_) {
            /* [2026-12-19 §T3] 战术事件 (4 类): 8100 维 π_opp 的低维高信噪比替代 */
            Net::Layers l;
            l.push_back(Layer<Linear>::_(hDim, 4, true, withGrad));
            auxTactics_ = Net(l);
            scaleLayerInit(auxTactics_);
            std::fprintf(stderr,
                         "[PPO] 辅助头（对手下一步战术事件: 4 类）已建: h=%d -> 4, %lld 参数\n",
                         hDim, auxTactics_.paramCount());
        }
        if (auxEndHead_) {
            /* [2026-12-19 §T5] 终局方式 (5 类): 价值头是标量期望, 不含"怎么结束" */
            Net::Layers l;
            l.push_back(Layer<Linear>::_(hDim, 5, true, withGrad));
            auxEnd_ = Net(l);
            scaleLayerInit(auxEnd_);
            std::fprintf(stderr,
                         "[PPO] 辅助头（终局方式: 5 类）已建: h=%d -> 5, %lld 参数\n",
                         hDim, auxEnd_.paramCount());
        }
        if (auxDangerHead_) {
            /*
               [2026-12-18 §T5-rev] 用户口径: "危险棋子预测是指预测我方将要被吃的棋子"。
               所以输出是 **90 格逐格 sigmoid**（多标签 BCE）: 一格一个"这枚子会被吃吗",
               集合可以为空（= 这个窗口内不丢子）也可以有多枚（连丢两子）。
               ⚠ 用 Linear 输出层 + 在 `auxDangerGrad` 里自己做 sigmoid:本仓库没有
                 `Layer<Sigmoid>`（层类型表 `LAYER_*` 里也没有），而反向本来就在
                 `headBackwardSparse` 里手工做, 自己算 sigmoid 是最小改动。
            */
            Net::Layers l;
            l.push_back(Layer<Linear>::_(hDim, 91, true, withGrad));
            auxDanger_ = Net(l);
            scaleLayerInit(auxDanger_);
            std::fprintf(stderr,
                         "[PPO] 辅助头（危险棋子预测: 我方将要被吃的棋子）已建: h=%d -> 91 "
                         "(我方棋子格 ∪{不丢子} 上的 softmax, 单类 CE), %lld 参数\n",
                         hDim, auxDanger_.paramCount());
        }
        std::fflush(stderr);
    }
}

RL::Tensor &RL::PPO::action(const Tensor &state)
{
    /*
       [2026-11 O17] 共享口径走 `SharedTrunkNet`: 骨干前向那一步必须**经过那个类**,
       否则 `trunkForwards` 这个计数器就只统计"融合路径"的调用, 拿不到"每模拟到底
       跑了几次骨干"的真实读数 (第一版就是这样, `test_ppomcts` 测试 19 的 [b]
       当场把它抓出来: 关掉融合之后计数恒为 0)。
       分离口径一个字都没变。
    */
    if (sharedTrunk_) {
        sharedTrunk_->forwardTrunk(state);
        return sharedTrunk_->policyFromTrunk();
    }
    return actorP.forward(state);
}

/* ------------------------------------------------------------------
 *  actionMasked (R1): 只算 idx 里那些动作的策略概率
 *
 *  等价性: 全量 softmax 的输出在子集上重新归一化之后 == 在子集上直接 softmax
 *  (公共因子 exp(-m) 被归一化约掉)。所以这条路径**只改速度不改语义** ——
 *  这是"R1 不需要重训"的全部依据。
 *
 *  回退: 头不支持稀疏 (非 softmax 头 / 非全连接) 或 sparseLogits 拒绝了这次的形状
 *  时, 老老实实跑一次全量前向再取子集 —— 数值一致, 只是慢。
 * ------------------------------------------------------------------ */
bool RL::PPO::actionMasked(const Tensor &state,
                           const std::vector<int> &idx,
                           std::vector<float> &probs)
{
    probs.clear();
    if (idx.empty()) {
        return false;
    }

    /* ---- 回退路径: 全量前向 + 子集归一 ---- */
    auto denseFallback = [&]() {
        Tensor &full = actorP.forward(state);
        probs.assign(idx.size(), 0.0f);
        double sum = 0.0;
        for (std::size_t i = 0; i < idx.size(); i++) {
            const int a = idx[i];
            const float p = (a >= 0 && a < actionDim) ? full[(std::size_t)a] : 0.0f;
            probs[i] = p;
            sum += (double)p;
        }
        if (sum > 1e-12) {
            const float inv = (float)(1.0 / sum);
            for (std::size_t i = 0; i < probs.size(); i++) {
                probs[i] *= inv;
            }
        } else {
            /* 全都被压到 0 的退化情形: 给合法集上的均匀分布, 而不是全 0 */
            const float u = 1.0f / (float)probs.size();
            for (std::size_t i = 0; i < probs.size(); i++) {
                probs[i] = u;
            }
        }
        return true;
    };

    if (!actorP.sparseOutputSupported()) {
        return denseFallback();
    }

    /* ---- 稀疏路径: 骨干只跑到倒数第二层, 头只算 idx 那几行 ---- */
    /*
       [2026-11 O17] 共享口径: 骨干前向 + 稀疏列都经 `SharedTrunkNet` (h 是同一份
       trunk 的输出, 策略头是单层)。这样 `trunkForwards` 才真正是"每模拟跑了几次骨干"
       的读数 —— 分离口径走下面那两行, 一个字没变。
    */
    Tensor &h = sharedTrunk_ ? sharedTrunk_->forwardTrunk(state) : actorP.forwardTrunk(state);
    std::vector<float> logits;
    const bool spOk = sharedTrunk_
                          ? sharedTrunk_->policySparseLogits(idx, logits)
                          : actorP.sparseLogits(h, idx, logits);
    if (!spOk || logits.size() != idx.size()) {
        return denseFallback();
    }

    /* 在 idx 上做数值稳定的 softmax (减最大值, 与 Softmax::f 同一口径) */
    float m = logits[0];
    for (std::size_t i = 1; i < logits.size(); i++) {
        if (logits[i] > m) {
            m = logits[i];
        }
    }
    double sum = 0.0;
    probs.resize(logits.size());
    for (std::size_t i = 0; i < logits.size(); i++) {
        const float e = std::exp(logits[i] - m);
        probs[i] = e;
        sum += (double)e;
    }
    if (!(sum > 1e-12) || !std::isfinite(sum)) {
        /* 极端情形 (logits 全 NaN/inf): 退化成合法集上的均匀分布 */
        const float u = 1.0f / (float)probs.size();
        for (std::size_t i = 0; i < probs.size(); i++) {
            probs[i] = u;
        }
        return true;
    }
    const float inv = (float)(1.0 / sum);
    for (std::size_t i = 0; i < probs.size(); i++) {
        probs[i] *= inv;
    }
    return true;
}

/* ------------------------------------------------------------------
 *  [2026-11 M2b] 价值输出的**读侧**上界
 *
 *  为什么需要它 (本轮实测): 默认 RMSProp 口径下 `|V| 均值 1.27` 而训练目标 `|target| 均值 0.50`
 *  —— **2.5 倍**。价值头是单层 Linear, 输出无界; 而 MCTS 的 PUCT 里 Q 与先验项**直接相加**,
 *  所以"V 的尺度"会改变探索/利用的实际配比, 不只是好看不好看的问题。
 *
 *  做法: `V = L·tanh(raw/L)` —— 在 0 附近**导数恰为 1**(不改变小值的含义), 在 ±L 处饱和。
 *  与 `L·tanh(raw)` 的区别就在这里: 后者的斜率是 1/L, 会把所有输出整体压小。
 *
 *  ⚠ 这是**读侧**约束 (只作用于 `value()` 这条出口: MCTS 叶子估值 / 自举 / 面板读数),
 *    **训练前向不变** —— 权重文件不变、默认关掉时逐位相同。代价也在这里:
 *    如果 raw 一路长出界, tanh 会饱和 ⇒ 读侧完全失去区分度。所以必须同时记
 *    `valueBoundHits()`: "有多少次真的被压住了"。它≈0 时这个开关是惰性的 (无害),
 *    很高时说明**训练侧没有约束**才是真问题 (那需要改输出层, 属于下一层的结构改动)。
 * ------------------------------------------------------------------ */
float RL::PPO::boundValue(float raw)
{
    if (valueBound <= 0.0f) { return raw; }
    valueBoundSeen_++;
    if (std::fabs(raw) > valueBound) { valueBoundHits_++; }
    const float z = raw / valueBound;
    return valueBound * std::tanh(z);
}

float RL::PPO::value(const Tensor &state)
{
    /* [2026-11 O17] 共享口径: 骨干前向 + 价值头都经 `SharedTrunkNet` (计数器要如实) */
    if (sharedTrunk_) {
        sharedTrunk_->forwardTrunk(state);
        return boundValue(sharedTrunk_->valueFromTrunk());
    }
    RL::Tensor &v = critic.forward(state);
    return boundValue(v[0]);
}

/*
 * ==================================================================
 *  [2026-11 O17] 共享 trunk 的公开入口 + "actor 侧/critic 侧" 的层清单
 * ==================================================================
 */

/*
   一次骨干前向同时给"合法集上的策略概率"与"价值"。

   语义等价性 (这是它能替换"两次调用"的全部依据):
     * 策略: 分离口径下 `actionMasked(state, legalIdx)` 内部就是
       `forwardTrunk` -> 头只在 legalIdx 上算 logit -> **合法集上** softmax;
       共享口径下 h 来自同一条骨干 (同一批权重) ⇒ 同一批 logit ⇒ 同一个分布;
     * 价值: 分离口径下 `value(state)` = critic 的 Tanh(h) -> Linear;
       共享口径下价值头吃的是**同一个** Tanh(h)。
   ⇒ 唯一的差别是"骨干前向从 2 次降到 1 次", 数值口径一个字没改。

   返回 false 的三种情形 (都必须由调用方回退, 不能当"0 概率"用):
     ① 不是共享口径 (`hasSharedTrunk()` 为假);
     ② 头不支持稀疏列 (`sparseLogits`);
     ③ idx 越界 (与 `iFcLayer::sparseLogits` 同一条契约)。
*/
bool RL::PPO::evalLeafShared(const Tensor &state,
                            const std::vector<int> &legalIdx,
                            std::vector<float> &probs,
                            float &valueOut)
{
    probs.clear();
    valueOut = 0.0f;
    if (!sharedTrunk_) {
        return false;
    }
    sharedTrunk_->forwardTrunk(state);
    /*
       [2026-11 C4] 策略概率走**唯一出口** `policyProbs` —— 分层口径下它算的是
       π(from)·π(to|from), 扁平口径下就是原来的子集 softmax。搜索与训练共用这一份,
       所以"两边对同一局面给出不同 π"这种静默错位在结构上不可能发生。
    */
    if (!sharedTrunk_->policyProbs(legalIdx, probs) || probs.size() != legalIdx.size()) {
        return false;
    }
    valueOut = sharedTrunk_->valueFromTrunk();
    if (thinkingHead_) {
        sharedTrunk_->thinkSignals(thinkSignals_);
        thinkForwards_++;
    }
    return true;
}

/*
   [2026-11 C5] 思考信号的公开入口: 用**当前 h** 取两个 (0,1) 的控制信号。
   调用方必须已经跑过一次骨干前向 (搜索里就是 `evalLeafShared`), 它自己不会前向。
*/
bool RL::PPO::thinkSignals(std::vector<float> &out)
{
    out.clear();
    if (!sharedTrunk_ || !thinkingHead_) {
        return false;
    }
    return sharedTrunk_->thinkSignals(out);
}

/* 参数量: 共享口径 = 1 份骨干 + 2 个头 (分离口径 = actorP + critic) */
long long RL::PPO::paramCount() const
{
    if (sharedTrunk_) {
        return sharedTrunk_->paramCount();
    }
    return actorP.paramCount() + critic.paramCount();
}

/*
   actor 侧 = 策略网那一侧。共享口径下**骨干在 actor 视图里**(actorP 就是
   [骨干|策略头]), 所以 actor 侧照旧取 actorP —— 不需要特判。
   critic 侧才是需要特判的那一半: 共享口径下 critic 视图与 actorP 共用同一批骨干层,
   再取一次会把每个 MoE 层算两遍 (只读读数翻倍; `addAuxGradient` 更糟 —— 真的把
   辅助损失的梯度注入两次, 那是会改训练结果的)。
   ⇒ 共享口径下 critic 侧**只**返回价值头那一段 (它没有 MoE, 于是贡献为 0),
     这正是要的口径: 骨干只有一份, 它的路由统计只该被数一次。
*/
std::vector<RL::ISparseMoE *> RL::PPO::actorSideMoes()
{
    return sparseMoeLayers(actorP);
}

std::vector<RL::ISparseMoE *> RL::PPO::criticSideMoes()
{
    if (sharedTrunk_) {
        return std::vector<RL::ISparseMoE *>();     /* 价值头没有 MoE */
    }
    return sparseMoeLayers(critic);
}

std::vector<RL::iLayer *> RL::PPO::actorSideTokenMoes()
{
    return tokenMoeLayers(actorP);
}

std::vector<RL::iLayer *> RL::PPO::criticSideTokenMoes()
{
    if (sharedTrunk_) {
        return std::vector<RL::iLayer *>();         /* 价值头没有 token 级路由 */
    }
    return tokenMoeLayers(critic);
}

/*
 * ==================================================================
 *  [2026-11] resetNonParamState —— 把**非参数状态**复位到"刚建出来"的样子
 * ==================================================================
 *  为什么必须有这个入口 (本轮修 `test_match` 那 3 条红时挖出来的):
 *
 *  PPO 的 MoE 有两类 **loss-free 均衡偏置** (棋盘级 biasGate 与 token 级 bias),
 *  它们**故意**不进权重文件、也不被 `copyTo` / `Net` 拷贝复制 —— 代码里写得很清楚
 *  ("它是控制回路的状态, 不是学出来的参数", 见 sparse_moe.hpp 第 939/982 行)。
 *  这个口径本身是对的, 但它有一个**副作用**没人付过账:
 *
 *      **"载入同一份权重" 并不等于 "回到同一个模型"。**
 *
 *  偏置还在, 于是同一个局面会得到不同的先验/价值 —— 表现是"同一份权重、同一个
 *  开局、只换对手, 第一次训练损失就不一样"(这正是 `test_match` 实验 3 的红项),
 *  以及"后台训练同步回主 agent 之后读数对不上"。这类不一致**不会报任何错**。
 *
 *  ⇒ A/B 必须先复位它。本函数把两套偏置与批统计一起清零; 生产路径**不调用它**
 *    (那会改变训练行为), 只有"从同一出发点跑两条臂"的测试/bench 调。
 */
void RL::PPO::resetNonParamState()
{
    std::vector<ISparseMoE *> am = actorSideMoes();
    for (std::size_t i = 0; i < am.size(); i++) {
        am[i]->resetLossFreeBias();
        am[i]->resetUsage();
    }
    std::vector<ISparseMoE *> cm = criticSideMoes();
    for (std::size_t i = 0; i < cm.size(); i++) {
        cm[i]->resetLossFreeBias();
        cm[i]->resetUsage();
    }
    std::vector<iLayer *> at = actorSideTokenMoes();
    for (std::size_t i = 0; i < at.size(); i++) {
        at[i]->tokenMoeResetBias();
    }
    std::vector<iLayer *> ct = criticSideTokenMoes();
    for (std::size_t i = 0; i < ct.size(); i++) {
        ct[i]->tokenMoeResetBias();
    }
    resetMoeBatchStats();
}

void RL::PPO::resetMoeBatchStats(){
    /*
       [2026-10 第五轮] token 级 MoE 的批统计**无条件**复位: 它的偏置回路与辅助损失
       都依赖"本批统计从零开始", 与棋盘级 MoE 的 moeAuxCoef 是两套独立开关。
       没有 token MoE 的骨干上这两行是空循环 ⇒ 默认路径逐位不变。
    */
    std::vector<iLayer*> tokenActor = tokenMoeLayers(actorP);
    for (std::size_t i = 0; i < tokenActor.size(); i++) {
        tokenActor[i]->tokenMoeResetBatchStats();
    }
    std::vector<iLayer*> tokenCritic = criticSideTokenMoes();
    for (std::size_t i = 0; i < tokenCritic.size(); i++) {
        tokenCritic[i]->tokenMoeResetBatchStats();
    }
    if (moeAuxCoef <= 0.0f) {
        return;
    }
    std::vector<ISparseMoE*> actorMoes = sparseMoeLayers(actorP);
    for (std::size_t i = 0; i < actorMoes.size(); i++) {
        actorMoes[i]->resetBatchStats();
    }
    std::vector<ISparseMoE*> criticMoes = criticSideMoes();
    for (std::size_t i = 0; i < criticMoes.size(); i++) {
        criticMoes[i]->resetBatchStats();
    }
}

void RL::PPO::enableMlpGate(int hidden)
{
    if (hidden < 1) {
        return;
    }
    /*
       幂等守卫 (意图层面): "已经是 MLP 门控"就直接返回。
       ⚠ 单靠它**不够** —— 它挡不住"hidden 从 32 改成 64"这种重建 (那种重建会在
       已训练的门控上重抽初始化), 所以各 agent 的 `enableMlpGate` 还各自记着
       `gateMlpHidden` 做粗粒度去重 (那一层能挡住"同一 hidden 调两次")。
       真正的保护是调用纪律: 只在构造点之后、任何前向之前调用一次。
    */
    std::vector<ISparseMoE*> actorMoes = sparseMoeLayers(actorP);
    if (!actorMoes.empty() &&
        actorMoes[0]->gateStructure() == RL::GateStructure::Mlp) {
        return;
    }
    for (std::size_t i = 0; i < actorMoes.size(); i++) {
        actorMoes[i]->enableMlpGate(hidden);
    }
    std::vector<ISparseMoE*> criticMoes = criticSideMoes();
    for (std::size_t i = 0; i < criticMoes.size(); i++) {
        criticMoes[i]->enableMlpGate(hidden);
    }
}

void RL::PPO::applyMoeBiasUpdate()
{
    if (!moeLossFreeBias) {
        return;
    }
    std::vector<ISparseMoE*> actorMoes = sparseMoeLayers(actorP);
    for (std::size_t i = 0; i < actorMoes.size(); i++) {
        actorMoes[i]->setLossFreeBias(true, moeLossFreeBiasRate);
        actorMoes[i]->updateLossFreeBias();
    }
    std::vector<ISparseMoE*> criticMoes = criticSideMoes();
    for (std::size_t i = 0; i < criticMoes.size(); i++) {
        criticMoes[i]->setLossFreeBias(true, moeLossFreeBiasRate);
        criticMoes[i]->updateLossFreeBias();
    }
}

void RL::PPO::finalizeMoeBatch()
{
    /*
       [2026-10] **无条件**累计"训练侧"计数 —— 这一句与均衡开不开无关, 所以默认路径
       (moeLossFreeBias=false) 的**数值**逐位不变: `accumulateTrainBatch()` 只写
       `usageTrain`, 而那个数组只被诊断读数 `moeUsageSplit` 读, 不进任何前向/反向/梯度。
       为什么必须无条件: 它是"训练侧 vs 推理侧"这个拆分的唯一来源。放进
       `if (moeLossFreeBias)` 里会让所有没开偏置的臂读到一个空的训练侧,
       于是"辅助损失到底拉不拉得动负载"这个问题**根本没法量** —— 而那正是本轮要回答的。
    */
    std::vector<ISparseMoE*> actorMoes = sparseMoeLayers(actorP);
    std::vector<ISparseMoE*> criticMoes = criticSideMoes();
    for (std::size_t i = 0; i < actorMoes.size(); i++) {
        actorMoes[i]->accumulateTrainBatch();
    }
    for (std::size_t i = 0; i < criticMoes.size(); i++) {
        criticMoes[i]->accumulateTrainBatch();
    }
    /*
       偏置回路: 读的正是"本批各专家被选中多少次", 所以必须在 addAuxGradient
       (它末尾会清批统计) 与 RMSProp 之前。默认关时整段是空操作。
    */
    applyMoeBiasUpdate();
    /*
       [2026-10 第五轮] token 级 MoE 的批边界: 先偏置回路 (loss-free), 再(可选)辅助梯度,
       最后复位统计 —— 顺序与 `TokenMoEFFN::finalizeBatch` 内部一致。没有 token MoE 时
       这两行是空循环 ⇒ 默认路径逐位不变。
    */
    std::vector<iLayer*> tokenActor = tokenMoeLayers(actorP);
    for (std::size_t i = 0; i < tokenActor.size(); i++) {
        tokenActor[i]->tokenMoeFinalizeBatch();
    }
    std::vector<iLayer*> tokenCritic = criticSideTokenMoes();
    for (std::size_t i = 0; i < tokenCritic.size(); i++) {
        tokenCritic[i]->tokenMoeFinalizeBatch();
    }
}

void RL::PPO::accumulateGrad(const Tensor &state,
                             const Tensor &actionTarget,
                             float valueTarget,
                             float policyWeight)
{
    /*
       [2026-12] `policyWeight` = 这一步策略梯度的**回报权重** (`advantagePolicy` 打开时
       由 `learnSelfPlay` 传入, 见 ppo.h 的说明)。默认 1.0 ⇒ 与改动前逐位相同。
       它只缩放**策略项**的梯度 (dL/dlogit = w·(p − t)); 价值项仍按未加权的 MSE 学。
       这里刻意不改上报的 `ce` 数值: 界面那条"策略损失"曲线量的是**交叉熵本身**,
       乘一个回报权重就不再是损失 (而且会随回报符号变负)。
    */
    /*
       ============================================================
        顺序很重要: 标量损失必须在 backward() **之前**从网络输出里读出来。
       ============================================================
       `Layer::backward` 结束时会把自己的 o/e 清零 (见 layer.h / MlpExpert::backward),
       而 policy / v 是**网络最后一层的输出张量引用** —— backward 之后再读只会读到 0:

         * v[0] 恒为 0        -> lastLoss 恒等于 valueTarget²
         * policy[i] 恒为 0   -> lastActorLoss 恒等于 -ln(1e-8)·Σtarget = 18.4207

       也就是说改之前"界面上那条训练损失曲线"是个与训练状态无关的常数 ——
       实测: 17 轮学习中 lastLoss 一直 0.5625 (= 0.75²)、lastActorLoss 一直 18.4207,
       而同一时刻策略已经从 0.000142 涨到 0.5139、V 从 -0.04 走到 0.90。
       这类错误不会报异常, 只会让唯一的可观测指标失真。
    */

    /* ---- Actor: cross-entropy loss ---- */
    /*
       ================================================================
        [2026-11 O17] 共享 trunk 的分支: **一次骨干前向, 两份损失, 一次骨干反向**
       ================================================================
       顺序仍然是硬约束 (与 layer.h 的"backward 清 o/e"同一纪律):
         ① 骨干前向一次;
         ② 两个头各自前向 (都读同一个 h) —— **必须在任何反向之前**,
            因为头的 backward 会清掉自己的 o, 而另一个头还要读它自己的 o;
         ③ 两个头各自反向 -> 各自得到 dL/dh -> 相加;
         ④ 骨干按相加后的 dL/dh 反向一次。
       CE 数值与 err 都必须在 ③ 之前读 (backward 会把输出清零, 这一条在本函数顶部
       已经用一整段注释记过一次事故)。
       ================================================================
    */
    if (sharedTrunk_) {
        sharedTrunk_->forwardTrunk(state);
        Tensor &sp = sharedTrunk_->policyFromTrunk();
        double ceS = 0.0;
        for (std::size_t i = 0; i < sp.numel() && i < actionTarget.numel(); i++) {
            if (actionTarget[i] > 0.0f) {
                ceS -= (double)actionTarget[i] * std::log((double)sp[i] + 1e-8);
            }
        }
        Tensor ceLossS = Loss::CrossEntropy::df(sp, actionTarget);
        if (policyWeight != 1.0f) { simdops::mul(ceLossS.data(), ceLossS.data(), policyWeight, (std::size_t)ceLossS.numel()); }   /* v1: ceLossS *= policyWeight */

        const double vtS = (clampValue > 0.0f)
                               ? (double)std::min(std::max(valueTarget, -clampValue), clampValue)
                               : (double)valueTarget;
        criticDiag.total++;
        criticDiag.targetSum += (double)valueTarget;
        criticDiag.targetAbsSum += std::fabs((double)valueTarget);
        if (std::fabs((double)valueTarget) > criticDiag.targetAbsMax) {
            criticDiag.targetAbsMax = std::fabs((double)valueTarget);
        }
        if (clampValue > 0.0f && std::fabs((double)valueTarget) > (double)clampValue) {
            criticDiag.clamped++;
        }
        const float vvS = sharedTrunk_->valueFromTrunk();
        /* [2026-11 M2c] 走统一入口: 均值/最大值/饱和计数必须同源 */
        noteValueMag(std::fabs((double)vvS));
        const double errS = (double)vvS - vtS;

        sharedTrunk_->backwardDualDense(state, ceLossS, (float)vtS);

        batchLossSum += errS * errS;
        batchActorLossSum += ceS;
        batchLossCount++;
        return;
    }

    Tensor &policy = actorP.forward(state);
    double ce = 0.0;
    /*
       注意上界是 actionTarget.numel(): 动作空间 8100 维而目标通常稀疏 (访问分布只落在
       少数合法走法上), 但交叉熵仍要对整个分布求和 —— softmax 的归一化分母把概率质量
       分给了**全部** 8100 个槽位。
    */
    for (std::size_t i = 0; i < policy.numel() && i < actionTarget.numel(); i++) {
        if (actionTarget[i] > 0.0f) {
            ce -= (double)actionTarget[i] * std::log((double)policy[i] + 1e-8);
        }
    }
    Tensor ceLoss = Loss::CrossEntropy::df(policy, actionTarget);
    if (policyWeight != 1.0f) { simdops::mul(ceLoss.data(), ceLoss.data(), policyWeight, (std::size_t)ceLoss.numel()); }   /* v1: ceLoss *= policyWeight */
    actorP.backward(state, ceLoss);

    /* ---- Critic: MSE loss (目标按 clampValue 夹住, 见 ppo.h 的说明) ---- */
    const double vt = (clampValue > 0.0f)
                          ? (double)std::min(std::max(valueTarget, -clampValue), clampValue)
                          : (double)valueTarget;
    /*
       [诊断] 夹**前**的目标分布与夹住比例 —— 只有这一面能回答"clampValue 是不是设小了"
       (夹后的极值天生看不见夹了多少, 见 ppo.h 的 CriticDiag)。
    */
    criticDiag.total++;
    criticDiag.targetSum += (double)valueTarget;
    criticDiag.targetAbsSum += std::fabs((double)valueTarget);
    if (std::fabs((double)valueTarget) > criticDiag.targetAbsMax) {
        criticDiag.targetAbsMax = std::fabs((double)valueTarget);
    }
    if (clampValue > 0.0f && std::fabs((double)valueTarget) > (double)clampValue) {
        criticDiag.clamped++;
    }
    Tensor &v = critic.forward(state);
    const double err = (double)v[0] - vt;   /* backward 之前读 */
    noteValueMag(std::fabs((double)v[0]));
    Tensor valueTargetTensor(1, 1);
    valueTargetTensor[0] = (float)vt;
    Tensor mseLoss = Loss::MSE::df(v, valueTargetTensor);
    critic.backward(state, mseLoss);

    /*
       损失攒起来由 applyGradients 取**批平均** —— 一批里逐样本上报的话, 界面的
       "训练损失曲线"会变成逐样本抖动的噪声, 而且与 DQN 报"平均平方 TD 误差"的口径
       也对不上。
    */
    batchLossSum += err * err;
    batchActorLossSum += ce;
    batchLossCount++;
}

void RL::PPO::applyGradients(float lr)
{
    /*
       ---- 稀疏 MoE 的负载均衡辅助损失 ----
       必须在优化器之前、主反向之后: 本批每个层被选中的专家次数与门控概率之和都已经
       记好了, addAuxGradient 用它们算出"哪些专家被喂爆了", 把这些专家的 logit 压下去、
       把饿着的抬起来 (Switch Transformer 的 L_aux = E·Σ f_i·P_i 对 logits 的梯度)。
       缺了它路由会在几轮更新内坍缩 —— 实测见 test_ppomcts 的 MoE 诊断节。

       批大小: 累积 N 条之后这里注入的是一份**真正的批**估计 (均值场近似, 见
       sparse_moe.hpp 的说明), 比原来"一条样本注入一次"方差小得多。
    */
    if (moeAuxCoef > 0.0f) {
        std::vector<ISparseMoE*> actorMoes = sparseMoeLayers(actorP);
        for (std::size_t i = 0; i < actorMoes.size(); i++) {
            actorMoes[i]->addAuxGradient(moeAuxCoef);
        }
        std::vector<ISparseMoE*> criticMoes = criticSideMoes();
        for (std::size_t i = 0; i < criticMoes.size(); i++) {
            criticMoes[i]->addAuxGradient(moeAuxCoef);
        }
    }

    /*
       ---- 梯度裁剪口径 (2026-10) ----
       默认 `GRAD_CLIP_PER_TENSOR_UNIT_NORM` = 老行为 (逐张量单位范数归一), **逐位不变**。
       梯度范数只在"要它"的时候算 (`trackGradNorm` / 非 legacy 的裁剪口径) —— 算一次要把
       全部梯度读一遍, 而在 TB 骨干上优化器本来就占一步的 ~91%, 主路径上不该白加。
    */
    const bool needNorm = trackGradNorm || (gradClipMode != GRAD_CLIP_PER_TENSOR_UNIT_NORM);
    /*
       ================================================================
        [2026-11 O17] 共享 trunk 的优化器: **骨干只更新一次**
       ================================================================
       `actorP` 与 `critic` 在共享口径下是**共用同一批骨干层的两个视图** —— 直接沿用
       下面那两行 `RMSPropMode` 会让骨干被更新两次 (**等于把学习率乘 2**, 不是"多算
       一次"), 而且 `freezeCritic` 也会失去意义 (冻结 critic 就等于冻住整条链)。
       所以共享口径走 `SharedTrunkNet` 的三段各一次:
           骨干 + 策略头  = 一个 lr        (freezeCritic 不影响它们)
           价值头        = lr 或 (0, 0)    (冻结时与分离口径同一套"lr=0 且 decay=0")
       辅助损失同理: `criticSideMoes()` 在共享口径下返回空, 所以 `addAuxGradient`
       只注入一次 (见那个函数的说明)。
       ================================================================
    */
    if (sharedTrunk_) {
        if (needNorm) {
            actorGradNorm = sharedTrunk_->actorGradNorm();
            criticGradNorm = sharedTrunk_->valueGradNorm();
        }
        /*
           [2026-11 M1] 共享 trunk 口径**暂不支持 Adam** (`SharedTrunkNet` 只有 RMSPropMode)。
           这里不静默: 打开 Adam 却走共享 trunk 时, 每一次更新都会把这个计数 +1,
           面板与 `train_ppo` 都印出来 —— 于是"我开了 Adam 但没生效"是**可查的**,
           而不是"读数看起来一样"。
        */
        if (useAdam) { adamSharedTrunkFallbacks_++; }
        sharedTrunk_->RMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
        if (freezeCritic) {
            sharedTrunk_->valueRMSPropMode(0.0f, 0.9f, 0.0f, gradClipMode, gradClipNorm);
        } else {
            sharedTrunk_->valueRMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
        }
        learningSteps++;
        if (batchLossCount > 0) {
            lastLoss = batchLossSum / (double)batchLossCount;
            lastActorLoss = batchActorLossSum / (double)batchLossCount;
        }
        batchLossSum = 0.0;
        batchActorLossSum = 0.0;
        batchLossCount = 0;
        return;
    }
    if (needNorm) {
        actorGradNorm = actorP.gradNorm();
        criticGradNorm = critic.gradNorm();
    }
    /*
       [2026-11 M1] 优化器选择: RMSProp (默认, 逐位不变) / Adam。
       理由 (一句话): RMSProp 在这里是**逐坐标归一** ⇒ 每个参数的每步位移恒等于 `lr`,
       与梯度大小无关 (`optimize.h` 顶部 + O25 的 "V 冲到 +2.23 再振荡回 −0.70" 都在说这件事)。
       信号在 1e-2 量级时, 这个固定位移会把它淹掉 —— critic 的"|Q| 趴在 0.035 常数 /
       V 无区分度"正是"信号被淹"的形状。Adam 的一阶矩让持续同向的坐标走得更快、
       噪声方向互相抵消, 偏置修正还顺带修掉 RMSProp 冷启动那一步 `lr/√(1−ρ) ≈ 3.16·lr`。
       ⚠ 参数顺序与论文命名相反 (先一阶矩后二阶矩), 见 `Net::AdamMode` 的注释。
       ⚠ `sharedTrunk_` 口径**暂不支持** (上面那个分支里是显式分支 + 面板读数, 不静默回退)。
    */
    if (useAdam) {
        actorP.AdamMode(lr, adamBeta1, adamBeta2, weightDecay, gradClipMode, gradClipNorm);
    } else {
        actorP.RMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
    }
    /*
       [2026-10 第五轮] **冻结 critic** (`freezeCritic`): 只清零梯度、不移动权重。
       为什么需要这个开关 (不是"多一个超参"): chinesechess/docs/token_moe_agent_2026_10.md §6.0.1 的
       混搭消融给出了一个明确的读数 —— 一次 800 模拟的自我对弈微调之后, actor 与 critic
       **双双变差** (62.5% -> 40.0% / 47.5%)。叶子估值用的就是 critic, 所以"只想调策略
       却把估值一起带偏"是那条退化最可能的机制。这个开关把两半拆开:
         * 冻结时走**同一条** `RMSPropMode` 调用, 只是 `lr = 0` **且 `decay = 0`** ——
           ⚠ 只把 lr 设成 0 **不够**: `Optimize::RMSProp` 的更新式是
           `w = (1 − gamma)·w − lr·…`, 所以 `decay` 那一项会让权重每步缩 0.1%, 12 步后
           V(s) 就能测出差 (这个坑是 `test_ppomcts` 的测试 17 的 [a] 断言当场抓到的:
           `V(s) 0.17643763 -> 0.17532152`)。冻结必须两个都为 0。
         * 该调用末尾会把该批梯度清零 (`Layer::RMSProp` 里的 `g.zero()`), 所以不会留下
           "冻结期间累积、解冻后突然生效"的旧梯度。
         * 冻结时 critic 仍然**前向** (叶子估值要用它), 只是不更新。
       默认 `false` ⇒ 既有训练路径逐位不变 (这条 if 之外没有别的改动)。
    */
    /*
       [2026-11 M1 · Q3] **Adam 下不能沿用"lr=0 那一招"**:
       `AdamMode(0.0f, …)` 虽然不动权重, 但它照样会更新 `m / v` 与偏置修正的幂
       (`alpha_ / beta_`) —— 解冻之后那几步的有效步长就被冻结期的梯度污染了, 而且不报错。
       所以 Adam 口径下冻结改成"只把梯度乘 0"(`scaleGrad(0)`), **完全不碰优化器状态**;
       RMSProp 口径保持原样 (它那个 0.9/0.0 的调法已由 `test_ppomcts` 测试 17[a] 钉住)。
    */
    if (freezeCritic) {
        if (useAdam) {
            critic.scaleGrad(0.0f);      /* 只清零梯度, 不碰 m/v/t */
        } else {
            critic.RMSPropMode(0.0f, 0.9f, 0.0f, gradClipMode, gradClipNorm);
        }
    } else {
        if (useAdam) {
            critic.AdamMode(lr, adamBeta1, adamBeta2, weightDecay, gradClipMode, gradClipNorm);
        } else {
            critic.RMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
        }
    }
    learningSteps++;

    if (batchLossCount > 0) {
        lastLoss = batchLossSum / (double)batchLossCount;
        lastActorLoss = batchActorLossSum / (double)batchLossCount;
    }
    batchLossSum = 0.0;
    batchActorLossSum = 0.0;
    batchLossCount = 0;
}

void RL::PPO::trainStep(const Tensor &state,
                        const Tensor &actionTarget,
                        float valueTarget,
                        float lr)
{
    /* 单样本路径 = "清批统计 -> 累积 1 条 -> 应用"。批路径见 learnFromReplay()。 */
    resetMoeBatchStats();
    accumulateGrad(state, actionTarget, valueTarget);
    finalizeMoeBatch();
    applyGradients(lr);
}

void RL::PPO::addReplay(const Tensor &state,
                        const std::vector<int> &actionIdx,
                        const std::vector<float> &actionProb,
                        float valueTarget,
                        const std::vector<int> &legalIdx,
                        const std::vector<float> &oldProb,
                        const std::vector<int> &oppLegalIdx,
                        const std::vector<int> &oppTargetIdx,
                        const std::vector<float> &oppTargetProb,
                        bool hasPosEval,
                        float posEvalTarget,
                        bool hasDanger,
                        const std::vector<int> &dangerCells,
                        const std::vector<int> &myCellMask,
                        int dangerTarget,
                        bool hasTermEval,
                        float termEvalTarget,
                        bool hasTactics,
                        int tacticsClass,
                        bool hasEnd,
                        int endClass,
                        int sampledAction,
                        float advantage)
{
    if (actionIdx.empty()) {
        return;
    }
    ReplaySample s;
    s.state = state;              /* Tensor 赋值 = 深拷贝 (调用方的 state 每步会被重写) */
    s.actionIdx = actionIdx;
    s.actionProb = actionProb;
    s.legalIdx = legalIdx;
    /*
       [2026-12-18 §T5] 辅助任务目标 (对手在下一步的决策)。只在**三项都给全**时才收:
       缺一项就是半份目标, 学它等于拿"没被掩码的概率"当目标 (见 bc.h 第 1/2 条)。
       省掉这三项 (默认) ⇒ 与改动前逐位相同。
    */
    if (!oppLegalIdx.empty() && !oppTargetIdx.empty() &&
        oppTargetIdx.size() == oppTargetProb.size()) {
        s.oppLegalIdx = oppLegalIdx;
        s.oppTargetIdx = oppTargetIdx;
        s.oppTargetProb = oppTargetProb;
    }
    /* [2026-12-18 §T5] 局面评估预测 / 危险棋子预测的目标 (默认不带 ⇒ 逐位不变) */
    s.hasPosEval = hasPosEval;
    s.posEvalTarget = posEvalTarget;
    s.hasDanger = hasDanger;
    s.dangerCells = dangerCells;
    s.myCellMask = myCellMask;
    s.dangerTarget = dangerTarget;
    /* [2026-12-19 §T2] 终局势能预测的目标 Φ(s_N) */
    s.hasTermEval = hasTermEval;
    s.termEvalTarget = termEvalTarget;
    /* [2026-12-19 §T3/§T5] 战术事件类别 / 终局方式类别 */
    s.hasTactics = hasTactics;
    s.tacticsClass = tacticsClass;
    s.hasEnd = hasEnd;
    s.endClass = endClass;
    /*
       信任域样本: 只在"长度与 legalIdx 一致"时才收 —— 长度不符说明调用方给错了东西,
       宁可不裁剪 (退化成纯交叉熵) 也不能拿错位的分母算 ratio (那会把梯度方向弄反,
       而且不会报错)。见 ReplaySample::oldProb 的说明。
    */
    if (!oldProb.empty() && oldProb.size() == legalIdx.size()) {
        s.oldProb = oldProb;
    }
    s.valueTarget = valueTarget;
    /* [2026-12] 真 PPO 的两个字段 (默认 -1 / 0 ⇒ 老口径下不被读) */
    s.sampledAction = sampledAction;
    s.advantage = advantage;
    /* [2026-11 D0.1] 单调发号: 池年龄读数的唯一依据 (见 ReplaySample::addSerial) */
    s.addSerial = ++replayAdds_;
    /*
       [2026-11 S1] 池内局面重复率: 只记"不同 state 哈希数", 不回收 (读数是上界)。
       它决定 S2 (跨会话局面缓存) 值不值得做 —— 重复率高 = 缓存能省搜索。
    */
    /* [2026-11 S1] 封顶插入: 超过 kMaxHashTracked 之后读数变下界 (只会高估重复率) */
    if (stateHashes_.size() < kMaxHashTracked) {
        stateHashes_.insert(hashState(s.state));
    }
    /* [2026-11 D6] 池内 |target| 的跑动最大值 (信息量权重的归一化分母; 只增不减) */
    {
        const float at = std::fabs(valueTarget);
        if (at > infoMaxAbsTarget_) { infoMaxAbsTarget_ = at; }
    }
    /* [2026-11 Q5] 池内容的"口径画像": 设备学习路径靠这两个计数决定能不能接手
       (设备路径不支持 masked 目标与信任域, 见 PPO::lastGpuBailReason 的说明)。 */
    if (!s.legalIdx.empty()) { replayMasked_++; }
    if (!s.oldProb.empty()) { replayWithRatio_++; }
    replay.push_back(std::move(s));
    /* FIFO: 满了丢最老的一条 (deque 的 pop_front 是 O(1)) */
    while (replay.size() > replayCapacity) {
        replay.pop_front();
    }
}

/* ------------------------------------------------------------------
 *  [内部内核] 稀疏策略路径的前后半段 (在线 R2 与 BC 共用)
 * ------------------------------------------------------------------
 *  为什么把这两段从 accumulateGradSparse 里**原样搬出来**: 在线 (R2) 与 BC (行为克隆)
 *  的第一件事 (骨干 -> 头的合法列 -> 合法集 softmax) 与最后一件事 (头的合法行权重
 *  梯度 + 往下传 -> Net::backwardFrom) 是**同一件事**, 中间那一步才是差别
 *  (在线是 ratio 裁剪 / BC 是 p − t)。各写一份的话, "合法列口径"这条曾经修过缺陷
 *  (Z ≡ 1) 的东西就会有两份, 迟早只剩一份是对的 —— 本工程在 actionMasked / 稀疏头
 *  那条线上已经吃过同一个亏。
 *
 *  两个函数都是实现细节, 不是 API (头文件里也写明了"外部不要直接调用")。
 * ------------------------------------------------------------------ */

/*
 *  前半段: 骨干 -> 头的合法列 logits -> 合法集上的 softmax -> 目标对齐 -> CE 数值。
 *
 *  `degenerate` = 合法集上的指数和不是有限正数 (极端 logit 溢出)。这时 probs 保持
 *  **未归一化**的原值, 且调用方必须让 dlogit 恒为 0 (不更新) —— 与改动前的分支
 *  逐位相同。
 *  返回 false = 走不了稀疏路径 (头不支持 / 形状不符), 调用方自己决定回退方式。
 */
bool RL::PPO::sparsePolicyForward(const Tensor &state,
                                  const std::vector<int> &legalIdx,
                                  const std::vector<int> &targetIdx,
                                  const std::vector<float> &targetProb,
                                  std::vector<float> &probs,
                                  std::vector<float> &tgt,
                                  double &ce,
                                  bool &degenerate)
{
    probs.clear();
    tgt.clear();
    ce = 0.0;
    degenerate = true;

    /* ---- 1) 前向: 骨干到 h, 头只算合法列 ---- */
    Tensor &h = actorP.forwardTrunk(state);
    std::vector<float> logits;
    if (!actorP.sparseLogits(h, legalIdx, logits) || logits.size() != legalIdx.size()) {
        return false;
    }

    const std::size_t n = logits.size();
    /* 合法集上的数值稳定 softmax (与 R1 的推理路径同一口径) */
    float m = logits[0];
    for (std::size_t i = 1; i < n; i++) {
        if (logits[i] > m) { m = logits[i]; }
    }
    probs.assign(n, 0.0f);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        const float e = std::exp(logits[i] - m);
        probs[i] = e;
        sum += (double)e;
    }
    degenerate = !(sum > 1e-12) || !std::isfinite(sum);
    if (!degenerate) {
        const float inv = (float)(1.0 / sum);
        for (std::size_t i = 0; i < n; i++) { probs[i] *= inv; }
    }

    /* ---- 2) 目标对齐到合法集的顺序 (线性查找: n ~ 40, 可忽略) ---- */
    tgt.assign(n, 0.0f);
    for (std::size_t k = 0; k < targetIdx.size() && k < targetProb.size(); k++) {
        const int a = targetIdx[k];
        for (std::size_t i = 0; i < n; i++) {
            if (legalIdx[i] == a) { tgt[i] += targetProb[k]; break; }
        }
    }

    /* CE 数值 (上报口径, 与改动前一致) */
    for (std::size_t i = 0; i < n; i++) {
        if (tgt[i] > 0.0f) {
            ce -= (double)tgt[i] * std::log((double)probs[i] + 1e-8);
        }
    }
    return true;
}

/*
 * ------------------------------------------------------------------
 *  [内部内核] 稀疏策略路径的后半段: dlogit 已经算好, 落头的权重梯度 + 往下传
 * ------------------------------------------------------------------
 *  头的权重/偏置梯度只落在合法行; 往下传的梯度 ei = Wᵀ_legal·d 也只由合法行构成,
 *  之后交给 Net::backwardFrom 走骨干 (头那一层不再走通用 backward)。
 */
/*
   [2026-12-18 §T5] 抽出来的**头部反向**内核: 累积 head 的 w/b 梯度, 并把
   dL/dh 累加进 `eiAccum`（**不**立刻反传骨干）。
   抽出来的唯一理由: 辅助头与策略头吃**同一个 h**, 它们的 dL/dh 必须先相加再反传一次
   —— 分两次反传 = 骨干反向成本翻倍, 而且"两份梯度是否都进来了"没法断言。
   `sparsePolicyBackward` 现在就是它的薄包装 ⇒ 行为逐位不变 (同一个累加循环、同一个顺序)。
*/
void RL::PPO::headBackwardSparse(RL::iFcLayer *head, const Tensor &h,
                                 const std::vector<int> &legalIdx,
                                 const std::vector<float> &dlogit,
                                 std::vector<float> &eiAccum)
{
    if (head == nullptr) {
        return;
    }
    const std::size_t n = dlogit.size();
    const std::size_t in = head->inputDim;
    const std::size_t wRow = (std::size_t)head->w.stride()[0];     /* == in (行主序) */
    const float *hd = h.data();
    const float *wd = head->w.data();
    float *gwd = head->g.w.data();
    float *gbd = head->g.b.data();
    if (eiAccum.size() < in) { eiAccum.assign(in, 0.0f); }
    for (std::size_t i = 0; i < n; i++) {
        const float d = dlogit[i];
        if (d == 0.0f) {
            continue;       /* 梯度恰好为 0: 这一行不用动 (常见于 p == t 的槽位) */
        }
        const std::size_t a = (std::size_t)legalIdx[i];
        const float *wrow = wd + a * wRow;
        float *grow = gwd + a * wRow;
        for (std::size_t k = 0; k < in; k++) {
            grow[k] += d * hd[k];
            eiAccum[k] += wrow[k] * d;
        }
        if (head->bias && a < head->g.b.numel()) {
            gbd[a] += d;
        }
    }
}

void RL::PPO::sparsePolicyBackward(const Tensor &state,
                                   const std::vector<int> &legalIdx,
                                   const std::vector<float> &dlogit)
{
    const std::size_t headIndex = actorP.size() - 1;
    RL::iFcLayer *head = dynamic_cast<RL::iFcLayer *>(actorP[headIndex]);
    if (head == nullptr) {
        return;     /* 调用方已经检查过; 这里只是不让它变成空指针解引用 */
    }
    const std::size_t n = dlogit.size();
    Tensor &h = actorP[headIndex - 1]->o;

    const std::size_t in = head->inputDim;
    /*
       [2026-12-18 §T5] 头的权重/偏置梯度与 dL/dh 走**同一份内核** `headBackwardSparse`
       (辅助任务那一支也用它 ⇒ 两份累加口径不可能漂移)。行为与抽出前**逐位相同**:
       同一个循环、同一个累加顺序。
    */
    std::vector<float> ei(in, 0.0f);
    headBackwardSparse(head, h, legalIdx, dlogit, ei);

    /* ---- 骨干反向: 从头的前一层开始 (头那一层的 backward 已经手工做完) ---- */
    if (headIndex >= 1) {
        Tensor &eiTensor = actorP[headIndex - 1]->e;
        eiTensor = Tensor(in, 1);
        for (std::size_t k = 0; k < in; k++) {
            eiTensor[k] = ei[k];
        }
        actorP.backwardFrom(headIndex - 1, state);
    }
}

/*
 * ------------------------------------------------------------------
 *  [2026-12-18 §T5] 辅助任务梯度: 用**同一个 h** 预测**对手**的决策分布
 * ------------------------------------------------------------------
 *  口径 (与主策略的稀疏路径完全同源, 不是"另写一份 softmax"):
 *    * 合法集 = 对手那一步的**完整合法集** (`oppLegalIdx`) —— 分母必须覆盖全部合法着法,
 *      用对手搜索访问过的那几个当分母等于把没访问到的从策略里抹掉 (bc.h 第 1 条);
 *    * 掩码 softmax -> CE -> `dlogit = coef·(p − t)`;
 *    * 权重梯度落进 `auxOpp_` 那一层, dL/dh **累加**进 `eiAccum` (由调用方与主任务的
 *      dL/dh 相加后**一次**反传 ⇒ 骨干反向不翻倍)。
 *  返回 false = 没建这个头 / 目标没落在合法集里 (后者计数, 不学 —— 目标落空时 CE 恒 0
 *  而梯度是 π 而不是 0, 那是"用一条没有信息的样本改权重", 与 bcGradSparse 同一条纪律)。
 * ------------------------------------------------------------------
 */
bool RL::PPO::auxOppGradSparse(const Tensor &h,
                               const std::vector<int> &oppLegalIdx,
                               const std::vector<int> &oppTargetIdx,
                               const std::vector<float> &oppTargetProb,
                               float coef,
                               std::vector<float> &eiAccum)
{
    if (!auxOppHead_ || auxOpp_.size() == 0 || eiAccum.empty()) {
        return false;
    }
    if (!(coef != 0.0f) || oppLegalIdx.empty() || oppTargetIdx.empty() ||
        oppTargetIdx.size() != oppTargetProb.size()) {
        return false;
    }
    if (!targetCoveredByLegal(oppLegalIdx, oppTargetIdx, oppTargetProb)) {
        auxOppSkipped++;
        return false;
    }
    std::vector<float> logits;
    if (!auxOpp_.sparseLogits(h, oppLegalIdx, logits) || logits.size() != oppLegalIdx.size()) {
        auxOppSkipped++;
        return false;
    }
    const std::size_t n = logits.size();
    float m = logits[0];
    for (std::size_t i = 1; i < n; i++) { if (logits[i] > m) { m = logits[i]; } }
    std::vector<float> probs(n, 0.0f);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        probs[i] = std::exp(logits[i] - m);
        sum += (double)probs[i];
    }
    if (!(sum > 1e-12) || !std::isfinite(sum)) {
        auxOppSkipped++;
        return false;
    }
    const float inv = (float)(1.0 / sum);
    for (std::size_t i = 0; i < n; i++) { probs[i] *= inv; }

    /* 目标对齐到合法集的顺序 (与 sparsePolicyForward 同一写法) */
    std::vector<float> tgt(n, 0.0f);
    for (std::size_t k = 0; k < oppTargetIdx.size(); k++) {
        const int a = oppTargetIdx[k];
        for (std::size_t i = 0; i < n; i++) {
            if (oppLegalIdx[i] == a) { tgt[i] += oppTargetProb[k]; break; }
        }
    }
    double ce = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        if (tgt[i] > 0.0f) { ce -= (double)tgt[i] * std::log((double)probs[i] + 1e-8); }
    }
    std::vector<float> dlogit(n, 0.0f);
    for (std::size_t i = 0; i < n; i++) { dlogit[i] = coef * (probs[i] - tgt[i]); }

    RL::iFcLayer *auxHead = (auxOpp_.size() >= 1)
                                ? dynamic_cast<RL::iFcLayer *>(auxOpp_[auxOpp_.size() - 1])
                                : nullptr;
    if (auxHead == nullptr || auxHead->inputDim != h.numel()) {
        /* 形状不符 ⇒ 响亮计数并拒绝 (静默错位会是"辅助头学了别人的特征") */
        auxOppSkipped++;
        return false;
    }
    headBackwardSparse(auxHead, h, oppLegalIdx, dlogit, eiAccum);
    auxOppLossSum += ce * (double)coef;
    auxOppSamples++;
    auxOppBatchCount++;
    return true;
}

/*
 * ------------------------------------------------------------------
 *  [2026-12-18 §T5] 辅助任务 2: **局面评估预测**
 * ------------------------------------------------------------------
 *  目标 = 走子方视角的势能 Φ(s_t) ∈ (−1,1)（`evaluatePositional()` 的 tanh 归一,
 *  即经典评估器的蒸馏）。损失 = coef·(y − t)²，输出层是 Tanh ⇒ 天然落在 (−1,1),
 *  与目标同量纲 (用 Linear 输出会需要额外缩放, 那就多了一个要调的数)。
 *  dL/dz = 2·coef·(y − t)·(1 − y²)  —— Tanh 的导数用的是**输出** y, 不是 z,
 *  所以这里不需要再存一份 pre-activation (与 `Tanh::df` 同一条公式)。
 * ------------------------------------------------------------------
 */
bool RL::PPO::auxEvalGrad(const Tensor &h, float target, float coef,
                          std::vector<float> &eiAccum)
{
    if (!auxEvalHead_ || auxEval_.size() == 0 || eiAccum.empty()) {
        return false;
    }
    if (!(coef != 0.0f) || !std::isfinite((double)target)) {
        auxEvalSkipped++;
        return false;
    }
    RL::iFcLayer *head = dynamic_cast<RL::iFcLayer *>(auxEval_[auxEval_.size() - 1]);
    if (head == nullptr || head->inputDim != h.numel()) {
        auxEvalSkipped++;
        return false;
    }
    Tensor &out = auxEval_.forward(h);
    if (out.numel() < 1) {
        auxEvalSkipped++;
        return false;
    }
    const double y = (double)out[0];
    const double err = y - (double)target;
    const double dydz = 1.0 - y * y;
    std::vector<int> row(1, 0);
    std::vector<float> dlogit(1, (float)(2.0 * (double)coef * err * dydz));
    headBackwardSparse(head, h, row, dlogit, eiAccum);
    auxEvalLossSum += (double)coef * err * err;
    auxEvalSamples++;
    auxEvalBatchCount++;
    return true;
}

/*
 * ------------------------------------------------------------------
 *  [2026-12-19 §T1] 辅助任务 3: **危险棋子预测 = 我方将要被吃的棋子**（换标签空间）
 * ------------------------------------------------------------------
 *  用户口径 (2026-12-18): "危险棋子预测是指预测我方将要被吃的棋子"。
 *  本轮把**标签空间**换掉 —— 理由是一个实测数字:
 *
 *      90 格逐格独立 sigmoid 的逐格正例率 `p = 0.4971%`
 *      ⇒ 「输出常数 p」的 BCE 地板 H(p) = 0.0313, 而随机头是 0.693
 *      ⇒ 把 loss 从 0.69 压到 0.031 只需要**学会基率**, 占可降幅度的 95%;
 *        真正有用的"认出是哪一枚"只剩 0.031。所以"loss 掉了"说明不了任何事。
 *
 *  换成 **我方棋子格 ∪ {不丢子} 上的 softmax**（掩码池: ≤16 格 + 1 = ≤17 类）:
 *    * 先是"会不会丢"（约 30%/70%），再是"哪一枚"（类间竞争 —— softmax 天然做）；
 *    * 合法集就是 s_t 里我方的子, 长度只有个位数 ⇒ 梯度只落在那几行（与策略头的
 *      稀疏口径同一套路, 复用 `headBackwardSparse`）;
 *    * 一次丢多枚的样本极少（实测 0/38）⇒ 单类 CE 够用; 多枚时取**最贵的那一枚**
 *      （由调用方按子力给目标, 见 ppomcts_agent.cpp 的 dangerTarget）。
 *  ⚠ 目标格不在掩码里 ⇒ **丢弃并计数**（`auxDangerSkipped`），不静默学错东西。
 * ------------------------------------------------------------------
 */
/*
 * ------------------------------------------------------------------
 *  [2026-12-19 §T2] 辅助任务 2-bis: **终局势能预测**
 * ------------------------------------------------------------------
 *  目标 = `Φ(s_N)`（**终局**局面的势能）按步数奇偶翻到该步走子方视角（标签在
 *  `commitEpisode` 里算）。与 `auxEvalGrad` 的静态 Φ(s_t) 的区别是**信息增量**:
 *    * 静态 Φ(s_t) 只依赖当前局面 ⇒ 输入里就能算, 而且已被 PBRS 塑进价值目标;
 *    * Φ(s_N) 是**未来**的评估 ⇒ 预测它等于预测"这一局最后会打成什么局面"，
 *      而且比价值头的三值目标（±1/0，87% 是和棋 ⇒ 大批同一个数）稠密。
 *  损失与 `auxEvalGrad` 完全同构（Tanh + coef·(y−t)²），只是另一张网/另一条读数。
 * ------------------------------------------------------------------
 */
bool RL::PPO::auxTermEvalGrad(const Tensor &h, float target, float coef,
                              std::vector<float> &eiAccum)
{
    if (!auxTermEvalHead_ || auxTermEval_.size() == 0 || eiAccum.empty()) {
        return false;
    }
    if (!(coef != 0.0f) || !std::isfinite((double)target)) {
        auxTermEvalSkipped++;
        return false;
    }
    RL::iFcLayer *head = dynamic_cast<RL::iFcLayer *>(auxTermEval_[auxTermEval_.size() - 1]);
    if (head == nullptr || head->inputDim != h.numel()) {
        auxTermEvalSkipped++;
        return false;
    }
    Tensor &out = auxTermEval_.forward(h);
    if (out.numel() < 1) {
        auxTermEvalSkipped++;
        return false;
    }
    const double y = (double)out[0];
    const double err = y - (double)target;
    const double dydz = 1.0 - y * y;
    std::vector<int> row(1, 0);
    std::vector<float> dlogit(1, (float)(2.0 * (double)coef * err * dydz));
    headBackwardSparse(head, h, row, dlogit, eiAccum);
    auxTermEvalLossSum += (double)coef * err * err;
    auxTermEvalSamples++;
    auxTermEvalBatchCount++;
    return true;
}

/*
 * ------------------------------------------------------------------
 *  [2026-12-19 §T3] 辅助任务 4: **对手下一步的战术事件（4 类）**
 * ------------------------------------------------------------------
 *  类别: 0 = 无 / 1 = 吃我的子 / 2 = 将我 / 3 = 两者都有。
 *  为什么它比 8100 维的"对手完整决策"更值得留（判据）:
 *    * 信息增量 ✓: 是**未来事件**（对手下一步会干什么）；
 *    * 相关性 ✓✓: 直接就是"子力/将安全"，与价值的两个主成分一一对应；
 *    * 信噪比 ✓: 类别频率 10~40% 级 —— 没有危险头那种 0.5% 基率病;
 *    * 容量 ✓: 4 个输出（对照 π_opp 的 8100 行 × 137,700 参数）。
 *  实现: `Layer<Linear>` 输出 4 个 logit, 这里现算 softmax（与危险头同一套路）,
 *  `dlogit = coef·(p − t)` 喂给**同一个** `headBackwardSparse`。
 * ------------------------------------------------------------------
 */
bool RL::PPO::auxTacticsGrad(const Tensor &h, int cls, float coef,
                             std::vector<float> &eiAccum)
{
    const int k = 4;
    if (!auxTacticsHead_ || auxTactics_.size() == 0 || eiAccum.empty()) {
        return false;
    }
    if (!(coef != 0.0f) || cls < 0 || cls >= k) {
        auxTacticsSkipped++;
        return false;
    }
    RL::iFcLayer *head = dynamic_cast<RL::iFcLayer *>(auxTactics_[auxTactics_.size() - 1]);
    if (head == nullptr || head->inputDim != h.numel()) {
        auxTacticsSkipped++;
        return false;
    }
    Tensor &z = auxTactics_.forward(h);
    if (z.numel() < (std::size_t)k) {
        auxTacticsSkipped++;
        return false;
    }
    float m = z[0];
    for (int i = 1; i < k; i++) { if (z[(std::size_t)i] > m) { m = z[(std::size_t)i]; } }
    double sum = 0.0;
    std::vector<float> p((std::size_t)k, 0.0f);
    for (int i = 0; i < k; i++) {
        p[(std::size_t)i] = std::exp(z[(std::size_t)i] - m);
        sum += (double)p[(std::size_t)i];
    }
    if (!(sum > 1e-12) || !std::isfinite(sum)) {
        auxTacticsSkipped++;
        return false;
    }
    const float inv = (float)(1.0 / sum);
    std::vector<int> row((std::size_t)k);
    std::vector<float> dlogit((std::size_t)k, 0.0f);
    double ce = 0.0;
    for (int i = 0; i < k; i++) {
        row[(std::size_t)i] = i;
        p[(std::size_t)i] *= inv;
        const double t = (i == cls) ? 1.0 : 0.0;
        dlogit[(std::size_t)i] = (float)((double)coef * ((double)p[(std::size_t)i] - t));
        if (t > 0.0) { ce = -std::log((double)p[(std::size_t)i] + 1e-8); }
    }
    headBackwardSparse(head, h, row, dlogit, eiAccum);
    auxTacticsLossSum += ce * (double)coef;
    auxTacticsSamples++;
    auxTacticsBatchCount++;
    return true;
}

/*
 * ------------------------------------------------------------------
 *  [2026-12-19 §T5] 辅助任务 5: **终局方式（5 类）**
 * ------------------------------------------------------------------
 *  类别（该步走子方视角）: 0 我胜 / 1 我负 / 2 和·三次重复 / 3 和·60 回合无吃子 /
 *  4 和·其它（原因未知或台架截断）。
 *  为什么补它: 价值头是**标量期望**，不含"这一局会怎么结束"；而和棋占 **87%**、
 *  其中"三次重复"与"60 回合无吃子"是**两种完全不同的可操作对象**（一个要避免轮回，
 *  一个要推进吃子/换子）—— 这正是 87% 和棋这个症结缺的那一维。
 *  ⚠ 截断局自举（`outcomeAlreadyShaped=true`）**不给**这个目标: 那一局没有"终局"。
 * ------------------------------------------------------------------
 */
bool RL::PPO::auxEndGrad(const Tensor &h, int cls, float coef,
                         std::vector<float> &eiAccum)
{
    const int k = 5;
    if (!auxEndHead_ || auxEnd_.size() == 0 || eiAccum.empty()) {
        return false;
    }
    if (!(coef != 0.0f) || cls < 0 || cls >= k) {
        auxEndSkipped++;
        return false;
    }
    RL::iFcLayer *head = dynamic_cast<RL::iFcLayer *>(auxEnd_[auxEnd_.size() - 1]);
    if (head == nullptr || head->inputDim != h.numel()) {
        auxEndSkipped++;
        return false;
    }
    Tensor &z = auxEnd_.forward(h);
    if (z.numel() < (std::size_t)k) {
        auxEndSkipped++;
        return false;
    }
    float m = z[0];
    for (int i = 1; i < k; i++) { if (z[(std::size_t)i] > m) { m = z[(std::size_t)i]; } }
    double sum = 0.0;
    std::vector<float> p((std::size_t)k, 0.0f);
    for (int i = 0; i < k; i++) {
        p[(std::size_t)i] = std::exp(z[(std::size_t)i] - m);
        sum += (double)p[(std::size_t)i];
    }
    if (!(sum > 1e-12) || !std::isfinite(sum)) {
        auxEndSkipped++;
        return false;
    }
    const float inv = (float)(1.0 / sum);
    std::vector<int> row((std::size_t)k);
    std::vector<float> dlogit((std::size_t)k, 0.0f);
    double ce = 0.0;
    for (int i = 0; i < k; i++) {
        row[(std::size_t)i] = i;
        p[(std::size_t)i] *= inv;
        const double t = (i == cls) ? 1.0 : 0.0;
        dlogit[(std::size_t)i] = (float)((double)coef * ((double)p[(std::size_t)i] - t));
        if (t > 0.0) { ce = -std::log((double)p[(std::size_t)i] + 1e-8); }
    }
    headBackwardSparse(head, h, row, dlogit, eiAccum);
    auxEndLossSum += ce * (double)coef;
    auxEndSamples++;
    auxEndBatchCount++;
    return true;
}

bool RL::PPO::auxDangerGrad(const Tensor &h, const std::vector<int> &maskCells, int targetCell,
                            float coef, std::vector<float> &eiAccum)
{
    if (!auxDangerHead_ || auxDanger_.size() == 0 || eiAccum.empty()) {
        return false;
    }
    const int kCells = 90;
    const int kNone = kCells;      /* "不丢子"那一类 */
    if (!(coef != 0.0f) || maskCells.empty()) {
        auxDangerSkipped++;
        return false;
    }
    RL::iFcLayer *head = dynamic_cast<RL::iFcLayer *>(auxDanger_[auxDanger_.size() - 1]);
    if (head == nullptr || head->inputDim != h.numel()) {
        auxDangerSkipped++;
        return false;
    }
    /* 合法集 = 我方棋子格 ∪ {不丢子} */
    std::vector<int> legal;
    legal.reserve(maskCells.size() + 1);
    for (std::size_t k = 0; k < maskCells.size(); k++) {
        const int c = maskCells[k];
        if (c < 0 || c >= kCells) {
            auxDangerSkipped++;
            return false;        /* 掩码越界: 整条丢弃 */
        }
        legal.push_back(c);
    }
    legal.push_back(kNone);
    int tgt = (targetCell < 0) ? kNone : targetCell;
    bool covered = false;
    for (std::size_t i = 0; i < legal.size(); i++) {
        if (legal[i] == tgt) { covered = true; break; }
    }
    if (!covered) {
        auxDangerSkipped++;
        return false;            /* 目标格不在掩码里: 丢弃 (半份标签比没有更糟) */
    }
    std::vector<float> logits;
    if (!auxDanger_.sparseLogits(h, legal, logits) || logits.size() != legal.size()) {
        auxDangerSkipped++;
        return false;
    }
    const std::size_t n = logits.size();
    float m = logits[0];
    for (std::size_t i = 1; i < n; i++) { if (logits[i] > m) { m = logits[i]; } }
    std::vector<float> probs(n, 0.0f);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        probs[i] = std::exp(logits[i] - m);
        sum += (double)probs[i];
    }
    if (!(sum > 1e-12) || !std::isfinite(sum)) {
        auxDangerSkipped++;
        return false;
    }
    const float inv = (float)(1.0 / sum);
    for (std::size_t i = 0; i < n; i++) { probs[i] *= inv; }
    double ce = 0.0;
    std::vector<float> dlogit(n, 0.0f);
    for (std::size_t i = 0; i < n; i++) {
        const double t = (legal[i] == tgt) ? 1.0 : 0.0;
        dlogit[i] = (float)((double)coef * ((double)probs[i] - t));
        if (t > 0.0) { ce = -std::log((double)probs[i] + 1e-8); }
    }
    headBackwardSparse(head, h, legal, dlogit, eiAccum);
    auxDangerLossSum += ce * (double)coef;
    auxDangerSamples++;
    auxDangerBatchCount++;
    return true;
}

/* ------------------------------------------------------------------
 *  [2026-11 O17] policyDlogit —— dL/dlogit 的**唯一**算法
 * ------------------------------------------------------------------
 *  原样搬自 `accumulateGradSparse` 的内联块 (逐行相同, 连注释一起搬), 抽出来的
 *  唯一理由是"共享 trunk"那一支也要用同一份: 它与分离口径的差别只在**梯度往哪里
 *  走**, 而 dlogit 的算法一个字都不能变 —— 两份实现必然漂移。
 *
 *  这里**直接算 dL/dlogit**, 不走"先算 dL/dπ 再乘 softmax 雅可比"那条路 ——
 *  2026-09 踩过一次坑, 记下来免得再犯:
 *    * 交叉熵对 logit 的梯度就是 **(p − t)** (这是 z 的函数, 不是常数);
 *    * 而"先写 dL/dπ 再套雅可比"要求写的是 **dL/dπ = −t/p**, 不是 −t。
 *      我第一版把 `g_i = −t_i` 当成 dL/dπ 套进雅可比, 结果梯度被整体缩小
 *      `p_i` 倍 (正交性: 雅可比把常数向量投影掉了), test_grad 的 E 节用中心差分
 *      当场抓到 (解析/差分 = 0.129 的常数倍)。
 *  现在两种目标都直接给 logit 梯度, 形式统一:
 *
 *    CE 目标      : L = −Σ_a t_a·log p_a          ->  dL/dz_i = p_i − t_i
 *    裁剪代理目标 : L = −Σ_a min(ρ_a·A_a, clip(ρ_a,1±ε)·A_a),  A_a = t_a − p_old,a
 *                   对**单样本**策略梯度, ∂ρ_a/∂z_i = ρ_a(δ_ai − p_i), 于是
 *                   dL/dz_i = −[未裁剪项]·ρ_i·A_i + p_i·Σ_a [未裁剪项]·ρ_a·A_a
 *                           = Σ_a Σ_a' ... 化简后 = (p_i·Σ_a k_a) − k_i,
 *                   其中 k_a = [未裁剪]·ρ_a·A_a。这一条由 test_grad/test_ppomcts
 *                   的中心差分与"收紧裁剪位移更小"两条断言共同钉住。
 *    熵奖励       : + entropyCoef·(−Σ_a p_a log p_a) 对 z 的梯度 =
 *                   entropyCoef·( −p_i·(log p_i + 1) + p_i·Σ_a p_a(log p_a + 1) )
 *                   = entropyCoef·p_i·(H̃ − log p_i − 1),  H̃ = Σ_a p_a(log p_a + 1)
 *                   (写成"p_i 乘一个中心化项"是必须的: 熵对 z 的梯度天然与 z 的
 *                    平移无关, 少掉那个中心化项就等价于给所有 logit 加了一个常数,
 *                    对 softmax 无害但会让 dlogit 不满足 Σ dlogit = 0。)
 * ------------------------------------------------------------------ */
void RL::PPO::policyDlogit(const std::vector<float> &probs,
                           const std::vector<float> &tgt,
                           const std::vector<float> &oldProb,
                           bool degenerate,
                           std::vector<float> &dlogit)
{
    const std::size_t n = probs.size();
    dlogit.assign(n, 0.0f);
    if (degenerate) {
        return;         /* 退化 (指数和不是有限正数): 一律不更新 */
    }

    /* k_a: 每个动作在 logit 空间里的"有效优势权重" */
    std::vector<float> k(n, 0.0f);
    const bool useRatio = (clipEps > 0.0f) && (oldProb.size() == n);
    if (useRatio) {
        std::size_t nClipped = 0;
        for (std::size_t i = 0; i < n; i++) {
            const float po = (oldProb[i] > 1e-8f) ? oldProb[i] : 1e-8f;
            const float rho = probs[i] / po;
            const float adv = tgt[i] - oldProb[i];
            const float rhoClipped = std::min(std::max(rho, 1.0f - clipEps),
                                              1.0f + clipEps);
            /* 取 min 的那一支: 裁剪支更小时 (且继续朝原方向不会改善) 梯度记 0 */
            const bool clipped = (rhoClipped * adv) < (rho * adv);
            if (clipped) { nClipped++; }
            k[i] = clipped ? 0.0f : (rho * adv);
        }
        /*
           [2026-11 D0.3] 信任域读数: 被裁掉的坐标份额。

           为什么必须量出来: 这一项是"白花的复用"的唯一度量 —— 一条老样本被抽中,
           前向+反向的钱都付了, 而 `oldProb` 是入库时的策略概率, rho 早已跑出
           1±clipEps ⇒ 每个坐标都记 0 ⇒ **这一步没有任何梯度**。没有这个读数时,
           "池子里的老样本到底有没有被用上"只能靠猜 (面板以前只有 loss 与 learnSteps)。
           口径: 只在**真的走 ratio 分支**时计数 (纯交叉熵的样本不计入分母, 否则分母被稀释)。
        */
        clipCoords_ += (long long)nClipped;
        clipTotalCoords_ += (long long)n;
        clipSamples_++;
        if (nClipped == n) { fullyClippedSamples_++; }
    } else {
        /* 纯交叉熵: dL/dz_i = p_i − t_i 正好是"k_i = t_i"这一支 */
        for (std::size_t i = 0; i < n; i++) {
            k[i] = tgt[i];
        }
    }

    double kSum = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        kSum += (double)k[i];
    }
    /* 熵项的中心化常数 */
    double hTilde = 0.0;
    if (entropyCoef > 0.0f) {
        for (std::size_t i = 0; i < n; i++) {
            hTilde += (double)probs[i] * (std::log((double)probs[i] + 1e-8) + 1.0);
        }
    }
    for (std::size_t i = 0; i < n; i++) {
        double d = (double)probs[i] * kSum - (double)k[i];
        if (entropyCoef > 0.0f) {
            d += (double)entropyCoef * (double)probs[i]
                 * (hTilde - std::log((double)probs[i] + 1e-8) - 1.0);
        }
        dlogit[i] = (float)d;
    }
}

/* ------------------------------------------------------------------
 *  accumulateGradSparse (R2): 训练侧只算合法列
 *
 *  与 accumulateGrad 的差别只有 Actor 那一路 (critic 一字未改):
 *    前向: forwardTrunk -> 头只算 legalIdx 那几行的 logit -> **在合法集上** softmax
 *    损失: CE = -Σ_{合法} t_a·ln p_a
 *    梯度: softmax + CE 的解析梯度就是 `dL/dlogit_a = p_a - t_a`
 *    反向: 头的权重梯度只落在合法行; 往下传的梯度也只由合法行构成 (ei = W_legalᵀ·d),
 *          之后交给 Net::backwardFrom 走骨干 (头那一层不再走通用 backward)
 *
 *  这样每条样本省掉的是: 8100 行前向 + 8100 行反向 + 一次 8100 维 softmax/Jacobian,
 *  换成 ~40 行。语义上换掉了归一化口径 (Z ≡ 1)。
 *
 *  [2026-10 行为克隆] 第一件事与最后一件事已经抽成上面的两个内核函数, 与
 *  `bcGradSparse` (BC) 共用; 本函数保留的是**在线**那一条 dlogit (ratio 裁剪 + 熵项)。
 * ------------------------------------------------------------------ */
void RL::PPO::accumulateGradSparse(const Tensor &state,
                                   const std::vector<int> &legalIdx,
                                   const std::vector<int> &targetIdx,
                                   const std::vector<float> &targetProb,
                                   float valueTarget,
                                   const std::vector<float> &oldProb,
                                   int sampledAction,
                                   float advantage)
{
    const std::size_t headIndex = actorP.size() - 1;
    RL::iFcLayer *head = (actorP.size() >= 2)
                             ? dynamic_cast<RL::iFcLayer *>(actorP[headIndex])
                             : nullptr;

    /* ---- 回退: 缺任何前提就回到全量口径 (慢, 但语义是旧的, 不会算错) ---- */
    if (head == nullptr || legalIdx.empty() || !actorP.sparseOutputSupported() ||
        head->g.w.numel() < head->w.numel()) {
        Tensor dense((std::size_t)actionDim, 1);
        dense.fill(0.0f);
        for (std::size_t k = 0; k < targetIdx.size() && k < targetProb.size(); k++) {
            const int a = targetIdx[k];
            if (a >= 0 && a < actionDim) {
                dense[(std::size_t)a] = targetProb[k];
            }
        }
        accumulateGrad(state, dense, valueTarget);
        return;
    }

    if (sharedTrunk_) {
        /*
           ================================================================
            [2026-11 C4] **分层口径的训练梯度** (只有 from 头存在时走这里)
           ================================================================
            损失精确分成两项 (推导见 shared_trunk.hpp 的类头):
                L = −Σ_f t_f·log π_from(f) − Σ_f Σ_t t_ft·log π_to(t|f)
            于是梯度是两块: dL/du (from 头) + dL/dz (策略头)。它们对 h 的梯度**相加**,
            与价值的 dL/dh 一起只让骨干反向一次 —— 这正是 O17 那份基础设施的复用。
            ⚠ 与扁平口径的 `policyDlogit` 是**两套**算法 (扁平那套带 clipEps/熵项;
              分层这套先只做纯交叉熵, 因为"两层 softmax 上的裁剪比"需要先定义
              ρ 是哪一个层级的比值 —— 那是下一项的工作, 文档里写明)。
           ================================================================
        */
        if (sharedTrunk_->hierEnabled()) {
            const std::size_t nh = legalIdx.size();
            std::vector<float> probsH, tgtH(nh, 0.0f);
            sharedTrunk_->forwardTrunk(state);
            if (!sharedTrunk_->policyProbs(legalIdx, probsH) || probsH.size() != nh) {
                /* 走不了分层归一: 退回全量口径 (慢, 但语义是旧的, 不会算错) */
                Tensor dense((std::size_t)actionDim, 1);
                dense.fill(0.0f);
                for (std::size_t k = 0; k < targetIdx.size() && k < targetProb.size(); k++) {
                    const int a = targetIdx[k];
                    if (a >= 0 && a < actionDim) { dense[(std::size_t)a] = targetProb[k]; }
                }
                accumulateGrad(state, dense, valueTarget);
                return;
            }
            for (std::size_t k = 0; k < targetIdx.size() && k < targetProb.size(); k++) {
                const int a = targetIdx[k];
                for (std::size_t i = 0; i < nh; i++) {
                    if (legalIdx[i] == a) { tgtH[i] += targetProb[k]; break; }
                }
            }
            double ceH = 0.0;
            for (std::size_t i = 0; i < nh; i++) {
                if (tgtH[i] > 0.0f) {
                    ceH -= (double)tgtH[i] * std::log((double)probsH[i] + 1e-8);
                }
            }
            /*
               [2026-11 C4+clip] 把信任域也交给分层口径: `oldProb` 就是入库时存下来的
               π_old(a) (合法集上), 它的按 from 分块求和就是 π_f_old —— 所以"ρ 是哪一级"
               这个问题的答案不需要任何新字段 (推导见 shared_trunk.hpp 的 hierGradients)。
               `entropyCoef` 在分层口径下**不参与** (见那里的说明与 test 断言)。
            */
            std::vector<float> dlogitH, dFromH;
            std::vector<int> fromIdxI;
            sharedTrunk_->hierGradients(legalIdx, probsH, tgtH, oldProb, clipEps,
                                        dlogitH, fromIdxI, dFromH);

            /* 价值头**必须先前向** (反向会清输出), 数值也要在反向之前读 */
            const double vtH = (clampValue > 0.0f)
                                   ? (double)std::min(std::max(valueTarget, -clampValue), clampValue)
                                   : (double)valueTarget;
            const float vvH = sharedTrunk_->valueFromTrunk();
            const double errH = (double)vvH - vtH;
            /* [C5] 思考头的自监督目标: (本轮目标的归一化熵, |价值目标|) */
            std::vector<float> thinkTgt;
            if (sharedTrunk_->thinkEnabled()) {
                double H = 0.0;
                for (std::size_t i = 0; i < nh; i++) {
                    if (probsH[i] > 0.0f) { H -= (double)probsH[i] * std::log((double)probsH[i]); }
                }
                const double hmax = std::log((double)nh > 1.0 ? (double)nh : 2.0);
                thinkTgt.push_back((float)((hmax > 1e-9) ? std::min(1.0, H / hmax) : 0.0));
                thinkTgt.push_back((float)std::min(1.0, std::fabs((double)vtH)));
            }

            std::vector<float> dhP, dhF, dhV, dhT;
            sharedTrunk_->backwardPolicySparse(legalIdx, dlogitH, dhP);
            sharedTrunk_->backwardFromHead(fromIdxI, dFromH, dhF);
            sharedTrunk_->backwardValue((float)vtH, dhV);
            if (!thinkTgt.empty()) {
                sharedTrunk_->backwardThink(thinkTgt, dhT);
            }
            std::size_t m = std::max(std::max(dhP.size(), dhF.size()),
                                     std::max(std::max(dhV.size(), dhT.size()), dhP.size()));
            dhP.resize(m, 0.0f);
            for (std::size_t i = 0; i < m; i++) {
                if (i < dhF.size()) { dhP[i] += dhF[i]; }
                if (i < dhV.size()) { dhP[i] += dhV[i]; }
                if (i < dhT.size()) { dhP[i] += dhT[i]; }
            }
            sharedTrunk_->backwardTrunk(state, dhP);

            criticDiag.total++;
            criticDiag.targetSum += (double)valueTarget;
            criticDiag.targetAbsSum += std::fabs((double)valueTarget);
            if (std::fabs((double)valueTarget) > criticDiag.targetAbsMax) {
                criticDiag.targetAbsMax = std::fabs((double)valueTarget);
            }
            if (clampValue > 0.0f && std::fabs((double)valueTarget) > (double)clampValue) {
                criticDiag.clamped++;
            }
            noteValueMag(std::fabs((double)vvH));
            batchLossSum += errH * errH;
            batchActorLossSum += ceH;
            batchLossCount++;
            return;
        }
    }

    /* ---- 1) 前向 + 2) 目标对齐 + CE 数值 (与 BC 共用同一份实现) ---- */
    std::vector<float> probs, tgt;
    double ce = 0.0;
    bool degenerate = false;
    if (!sparsePolicyForward(state, legalIdx, targetIdx, targetProb,
                             probs, tgt, ce, degenerate)) {
        Tensor dense((std::size_t)actionDim, 1);
        dense.fill(0.0f);
        for (std::size_t k = 0; k < targetIdx.size() && k < targetProb.size(); k++) {
            const int a = targetIdx[k];
            if (a >= 0 && a < actionDim) {
                dense[(std::size_t)a] = targetProb[k];
            }
        }
        accumulateGrad(state, dense, valueTarget);
        return;
    }

    const std::size_t n = probs.size();

    /*
       ---- 3) 策略项 ----
       [2026-12] **策略目标分家** (评估见 chinesechess/docs/ppo_vs_distill_split_2026_12.md):

         * `policyObjective == Distill` (默认) ⇒ 走 `policyDlogit` (**监督蒸馏**:
           `dL/dz = p − t`, 外加老式陈旧度闸门与熵项) —— **一行没改, 逐位不变**。
         * `policyObjective == ClippedPpo` ⇒ 走真 PPO: 只对 `sampledAction` 定义
           `rho = p(a)/p_old(a)`, 用 `advantage` 套裁剪代理。三条边界都是
           "拒绝 > 静默退化": 缺 sampledAction / 分层口径 / 稀疏头不可用 ⇒ 不产生
           策略梯度并计数。
    */
    std::vector<float> dlogit;
    if (policyObjective == PolicyObjective::ClippedPpo) {
        if (sharedTrunk_) {
            /*
               分层/共享口径拒绝: `hierEnabled()` 那一路的策略是"from 头 × to 头"的两级
               softmax, `rho` 定义在哪一级还没有定义 —— 宁可拒绝也不猜 (规则 8 的
               "静默语义变化"是这个仓库最贵的一类缺陷)。
            */
            ppoRefusedHier_++;
            ppoMissingAction_++;
            dlogit.assign(n, 0.0f);
        } else if (sampledAction < 0 || oldProb.size() != n) {
            /* 没有"实际走过的那一手" / 没有 p_old ⇒ 这一条在新口径下没有 ρ 可算 */
            ppoMissingAction_++;
            dlogit.assign(n, 0.0f);
        } else if (advantage < ppoAdvDropBelow) {
            /*
               [2026-12-23] **AWR 式"挑更好的数值来训练"**: A 低于门槛的样本直接不学
               （`ppoAdvDropBelow` 默认 −1e30 ⇒ 这一支永远不会走 ⇒ 逐位不变）。
               为什么要它: 优势是我们唯一"哪一步更好"的信号; AWR 的做法是只放大
               `A > 0` 那些步 (w = exp(A/β))。这里把它拆成两个可分别开关的件,
               这是"**丢**"的那一件 (另一件是下面的权重)。
               ⚠ 与裁剪分工不同: 裁剪管"这一样本能走多远", 这件管"要不要学它"。
            */
            ppoAdvDropped_++;
            dlogit.assign(n, 0.0f);
        } else {
            const bool ok = RL::ppoPolicyGradSparse(probs, oldProb, legalIdx, sampledAction,
                                                    advantage, clipEps, 1.0f, dlogit);
            if (ok) {
                ppoObjectiveSteps_++;
                ppoAdvAbsSum_ += std::fabs((double)advantage);
                ppoAdvCount_++;
                /* 熵项: 与新口径不冲突, 沿用同一个系数与同一个中心化公式 */
                if (entropyCoef > 0.0f && !degenerate) {
                    double hTilde = 0.0;
                    for (std::size_t i = 0; i < n; i++) {
                        hTilde += (double)probs[i] * (std::log((double)probs[i] + 1e-8) + 1.0);
                    }
                    for (std::size_t i = 0; i < n; i++) {
                        dlogit[i] += (float)((double)entropyCoef * (double)probs[i]
                                             * (hTilde - std::log((double)probs[i] + 1e-8) - 1.0));
                    }
                }
                /*
                   [2026-12-23] AWR 式的**权重**那一件: `w = exp(clamp(A/β, ±20))`。
                   A 已做局内标准化 (均值 0 / 标准差 1) ⇒ β 的单位是"几个标准差":
                   β=1 ⇒ A=+1σ 的步被放大 e 倍, A=−1σ 的步被缩到 1/e。
                   默认 β=0 ⇒ 不做任何缩放 (逐位不变)。
                */
                if (ppoAdvBeta > 0.0f) {
                    double x = (double)advantage / (double)ppoAdvBeta;
                    if (x > 20.0) { x = 20.0; }
                    if (x < -20.0) { x = -20.0; }
                    const float w = (float)std::exp(x);
                    for (std::size_t i = 0; i < n; i++) { dlogit[i] *= w; }
                    ppoWeightSum_ += (double)w;
                    ppoWeightCount_++;
                }
            } else {
                /*
                   false = 该样本不产生策略梯度 (被裁剪 / A≡0 / a 不在合法列里)。
                   裁剪份额是这个口径下唯一能看出"信任域在不在工作"的读数。
                */
                ppoClippedActions_++;
            }
        }
    } else {
        policyDlogit(probs, tgt, oldProb, degenerate, dlogit);
    }

    /*
       诊断钩子 (2026-09, 默认关闭): `test_grad` 的 E 节要确认"解析梯度是否等于
       p − t"。把 (probs, dlogit) 暴露出去比在测试里重新推一遍可靠 ——
       避免"用同一套公式证明自己"。
    */
    if (gradProbe != nullptr) {
        gradProbe->clear();
        for (std::size_t i = 0; i < n; i++) {
            gradProbe->push_back(probs[i]);      /* [2i]   p_i */
            gradProbe->push_back(dlogit[i]);     /* [2i+1] dL/dz_i */
        }
    }

    /*
       ================================================================
        [2026-11 O17] 共享 trunk: 价值头复用**同一个 h**, 两份梯度相加后一次进骨干
       ================================================================
       走到这里时 `sparsePolicyForward` 刚刚跑完骨干前向, 所以 `trunk.output()` 就是
       那个 h (`actorP` 是视图, 它的 forwardTrunk 跑的就是 sharedTrunk_->trunk)。
       于是价值**不需要**再跑一次骨干 —— 这是"每模拟前向 2 -> 1"在训练侧的同一件事。
       顺序仍与分离口径一致: 先读价值数值 (backward 会清输出), 再做反向。
       ================================================================
    */
    if (sharedTrunk_) {
        const float vv = sharedTrunk_->valueFromTrunk();
        const double vtS = (clampValue > 0.0f)
                               ? (double)std::min(std::max(valueTarget, -clampValue), clampValue)
                               : (double)valueTarget;
        criticDiag.total++;
        criticDiag.targetSum += (double)valueTarget;
        criticDiag.targetAbsSum += std::fabs((double)valueTarget);
        if (std::fabs((double)valueTarget) > criticDiag.targetAbsMax) {
            criticDiag.targetAbsMax = std::fabs((double)valueTarget);
        }
        if (clampValue > 0.0f && std::fabs((double)valueTarget) > (double)clampValue) {
            criticDiag.clamped++;
        }
        noteValueMag(std::fabs((double)vv));
        const double err = (double)vv - vtS;

        /*
           [2026-11 C5] 思考头的自监督目标 —— **与 C4 无关**, 所以这里也要接:
           目标来自"搜索本身已经给出的两个量" (本轮目标的归一化熵 / |价值目标|),
           不需要任何新标签。`thinkEnabled()` 为假时这一整段不执行。
        */
        std::vector<float> thinkTgt;
        if (sharedTrunk_->thinkEnabled()) {
            double H = 0.0;
            for (std::size_t i = 0; i < n; i++) {
                if (probs[i] > 0.0f) { H -= (double)probs[i] * std::log((double)probs[i]); }
            }
            const double hmax = std::log((double)((n > 1) ? n : 2));
            thinkTgt.push_back((float)((hmax > 1e-9) ? std::min(1.0, H / hmax) : 0.0));
            thinkTgt.push_back((float)std::min(1.0, std::fabs((double)vtS)));
        }

        sharedTrunk_->backwardDual(state, legalIdx, dlogit, (float)vtS,
                                   thinkTgt.empty() ? nullptr : &thinkTgt);

        batchLossSum += err * err;
        batchActorLossSum += ce;
        batchLossCount++;
        return;
    }

    /* ---- 4) + 5) 头的权重/偏置梯度 (只落合法行) + 骨干反向 (与 BC 共用) ---- */
    sparsePolicyBackward(state, legalIdx, dlogit);

    /* ---- Critic: 与全量路径完全一致 (只多一条值域约束, 见 ppo.h 的 clampValue) ---- */
    /*
       [2026-12-23] **加长 critic 更新周期**: 这一批不更 critic (见 learnFromReplay 里
       `criticUpdateThisBatch_` 的说明与 ppo.h 的 `ppoCriticEvery`)。
       ⚠ 整段跳过 = 连 `critic.forward` 都不跑 ⇒ 诊断累加也不计 (否则 critic 的读数会
         假装"学了 100 次"而其实只学了 100/K 次)。actor 那一支在上面已经做完。
    */
    if (!criticUpdateThisBatch_) {
        batchLossSum += 0.0;          /* critic 的 MSE 这一批没有读数 (不掺一个假的进去) */
        batchActorLossSum += ce;
        batchLossCount++;
        return;
    }
    const double vt = (clampValue > 0.0f)
                          ? (double)std::min(std::max(valueTarget, -clampValue), clampValue)
                          : (double)valueTarget;
    /* [诊断] 与全量路径同一口径 (见 ppo.h 的 CriticDiag 说明) */
    criticDiag.total++;
    criticDiag.targetSum += (double)valueTarget;
    criticDiag.targetAbsSum += std::fabs((double)valueTarget);
    if (std::fabs((double)valueTarget) > criticDiag.targetAbsMax) {
        criticDiag.targetAbsMax = std::fabs((double)valueTarget);
    }
    if (clampValue > 0.0f && std::fabs((double)valueTarget) > (double)clampValue) {
        criticDiag.clamped++;
    }
    Tensor &v = critic.forward(state);
    const double err = (double)v[0] - vt;
    noteValueMag(std::fabs((double)v[0]));
    Tensor valueTargetTensor(1, 1);
    valueTargetTensor[0] = (float)vt;
    Tensor mseLoss = Loss::MSE::df(v, valueTargetTensor);
    critic.backward(state, mseLoss);

    batchLossSum += err * err;
    batchActorLossSum += ce;
    batchLossCount++;
}

/* ==================================================================
 *  行为克隆 (BC, 2026-10) —— 只更新 actor
 *
 *  与 accumulateGradSparse 的两处刻意差异 (口径, 不是优化):
 *    1. 策略项**恒为纯交叉熵**: 不读 clipEps (没有旧策略, 信任域无从谈起),
 *       也不加熵奖励 (老师给的分布就是目标, 用熵去偏离它没有道理)。
 *    2. **critic 整段不存在**: 没有前向、没有反向、没有诊断累加、没有损失账本。
 *       "BC 不碰价值头"因此是结构性的, 而不是约定 (test_bc 用权重校验和钉住)。
 * ================================================================== */

void RL::PPO::bcGradDense(const Tensor &state, const Tensor &target)
{
    /*
       全量 8100 维口径的 actor 交叉熵 —— 这是 `bench_ppo_distill --actor=1` 在
       2026-09 用的那条路 (当时它是**唯一**的 BC 路径, 而在线训练已经换成 R2 合法列
       口径 ⇒ 两条路的归一化口径不一致)。现在它是 BC 的**对照臂**:
         * `maskedTrainHead = false` 时显式选它;
         * 稀疏路径不可用 (头不是"稀疏可算"的) 时回退到它。
       语义差别是可测的: 全量 softmax 会把概率质量分给非法槽位, 合法集上的总质量
       Z < 1 (实测均值 0.51~0.59), 于是同一个老师在两种口径下算出的 CE 不同 ——
       **两个口径的权重不能混着做增量对比**。
    */
    Tensor &policy = actorP.forward(state);     /* 数值必须在 backward 之前读 */
    double ce = 0.0;
    for (std::size_t i = 0; i < policy.numel() && i < target.numel(); i++) {
        if (target[i] > 0.0f) {
            ce -= (double)target[i] * std::log((double)policy[i] + 1e-8);
        }
    }
    Tensor ceLoss = Loss::CrossEntropy::df(policy, target);
    actorP.backward(state, ceLoss);

    bcLossSum += ce;
    bcSampleCount++;
}

RL::PPO::BcOutcome RL::PPO::bcGradSparse(const Tensor &state,
                                        const std::vector<int> &legalIdx,
                                        const std::vector<int> &targetIdx,
                                        const std::vector<float> &targetProb,
                                        float weight)
{
    /*
       [2026-12-18 §T5] 老签名 = 不带任何辅助目标的那个重载 (空 `BcAuxTargets`)。
       `aux.any() == false` ⇒ 走的是原来的 `sparsePolicyBackward` ⇒ **逐位相同**。
    */
    BcAuxTargets none;
    return bcGradSparse(state, legalIdx, targetIdx, targetProb, weight, none);
}

RL::PPO::BcOutcome RL::PPO::bcGradSparse(const Tensor &state,
                                        const std::vector<int> &legalIdx,
                                        const std::vector<int> &targetIdx,
                                        const std::vector<float> &targetProb,
                                        float weight,
                                        const BcAuxTargets &aux)
{
    /*
       [2026-12-18 §T2] AWR 的逐样本权重（默认 1.0f ⇒ 与改动前逐位相同）。
       `weight != 1.0f` 时**只允许**走稀疏(合法列掩码)口径: 全量那一支的梯度是
       `p − t` 的稠密版, 没法用"缩目标"表达加权 CE ⇒ 宁可拒绝并计数, 不静默按 1 学。
    */
    const bool weighted = !(weight == 1.0f);
    if (weighted && !(weight > 0.0f)) {
        return BcOutcome::TargetMissed;   /* w ≤ 0: 该样本在 AWR 目标里"不该学" */
    }
    /*
       ---- 0) 目标必须落在合法集里 (两个口径都要查) ----
       这一条**不是**可选的健全性检查: 目标落空时损失恒为 0 (读数完美), 而梯度是
       π 而不是 0 (见 ppo.h 的 bcTargetMisses 说明) —— 那是"用一条没有信息的样本
       改权重"。宁可丢弃并把它数出来。
    */
    if (!targetCoveredByLegal(legalIdx, targetIdx, targetProb)) {
        bcTargetMisses++;
        return BcOutcome::TargetMissed;
    }

    const std::size_t headIndex = actorP.size() - 1;
    RL::iFcLayer *head = (actorP.size() >= 2)
                             ? dynamic_cast<RL::iFcLayer *>(actorP[headIndex])
                             : nullptr;

    /* 目标摊开只用于回退/对照臂 */
    auto denseTarget = [&](Tensor &out) {
        out = Tensor((std::size_t)actionDim, 1);
        out.fill(0.0f);
        for (std::size_t k = 0; k < targetIdx.size() && k < targetProb.size(); k++) {
            const int a = targetIdx[k];
            if (a >= 0 && a < actionDim) {
                out[(std::size_t)a] += targetProb[k];
            }
        }
    };

    /* ---- 回退/对照: 全量口径 ---- */
    if (!maskedTrainHead || head == nullptr || legalIdx.empty() ||
        !actorP.sparseOutputSupported() || head->g.w.numel() < head->w.numel()) {
        if (weighted) {
            /* [2026-12-18 §T2] 加权样本不允许偷偷按 1.0 学 ⇒ 丢弃并计数 (AWR 读数会显示) */
            awrSkippedNoLegal++;
            return BcOutcome::TargetMissed;
        }
        Tensor dense;
        denseTarget(dense);
        bcGradDense(state, dense);
        bcSamples++;
        return BcOutcome::Dense;
    }

    std::vector<float> probs, tgt;
    double ce = 0.0;
    bool degenerate = false;
    if (!sparsePolicyForward(state, legalIdx, targetIdx, targetProb,
                             probs, tgt, ce, degenerate)) {
        Tensor dense;
        denseTarget(dense);
        bcGradDense(state, dense);
        bcSamples++;
        return BcOutcome::Dense;
    }

    const std::size_t n = probs.size();

    /*
       ---- 纯交叉熵: dL/dz_i = p_i − t_i ----
       (与在线路径同一个"直接给 logit 梯度"的写法; 不走 dL/dπ 再乘雅可比 ——
        那边要写 −t/π, 在 p → 0 时会爆, 见 accumulateGradSparse 里的长注释。)
    */
    std::vector<float> dlogit(n, 0.0f);
    if (!degenerate) {
        for (std::size_t i = 0; i < n; i++) {
            /* [2026-12-18 §T2] 权重只乘在 dlogit 上: w=1.0f 时 `1.0f*x == x` ⇒ 逐位不变。
               AWR 的"加权 CE"梯度就是 w·(p − t)（CE 对 logit 的导数乘常数）。 */
            dlogit[i] = weighted ? (weight * (probs[i] - tgt[i])) : (probs[i] - tgt[i]);
        }
    }

    /*
       诊断钩子: 与在线路径**同格式** (probs, dlogit 交替), 于是 test_bc 可以直接
       断言"BC 的解析梯度 == p − t"以及"非法列的 dlogit 恰好为 0"。
    */
    if (gradProbe != nullptr) {
        gradProbe->clear();
        for (std::size_t i = 0; i < n; i++) {
            gradProbe->push_back(probs[i]);
            gradProbe->push_back(dlogit[i]);
        }
    }

    /*
       [2026-12-18 §T5] 三个辅助任务（对手决策预测 / 局面评估预测 / 危险棋子预测）:
       `aux.any() == false` ⇒ 走原来的 `sparsePolicyBackward`（逐位不变）。
       给了 ⇒ 策略头的 dL/dh 与各辅助头的 dL/dh **相加后反传一次**（分几次反传 = 骨干
       反向成本翻几倍）。所有头的权重梯度写法都是同一个 `headBackwardSparse`。
    */
    if (!aux.any()) {
        sparsePolicyBackward(state, legalIdx, dlogit);
    } else {
        Tensor &h = actorP[headIndex - 1]->o;
        const std::size_t in = head->inputDim;
        std::vector<float> ei(in, 0.0f);
        headBackwardSparse(head, h, legalIdx, dlogit, ei);
        if (aux.auxOppCoef != 0.0f && aux.oppLegalIdx != nullptr &&
            aux.oppTargetIdx != nullptr && aux.oppTargetProb != nullptr) {
            /* 形状不符/目标落空/没建头: 内部计数并返回 false (只做主业) */
            auxOppGradSparse(h, *aux.oppLegalIdx, *aux.oppTargetIdx,
                             *aux.oppTargetProb, aux.auxOppCoef, ei);
        }
        if (aux.hasPosEval && aux.auxEvalCoef != 0.0f) {
            auxEvalGrad(h, aux.posEvalTarget, aux.auxEvalCoef, ei);
        }
        if (aux.hasTermEval && aux.auxTermEvalCoef != 0.0f) {
            auxTermEvalGrad(h, aux.termEvalTarget, aux.auxTermEvalCoef, ei);
        }
        if (aux.hasDanger && aux.auxDangerCoef != 0.0f && aux.dangerMask != nullptr) {
            auxDangerGrad(h, *aux.dangerMask, aux.dangerTarget, aux.auxDangerCoef, ei);
        }
        if (aux.hasTactics && aux.auxTacticsCoef != 0.0f) {
            auxTacticsGrad(h, aux.tacticsClass, aux.auxTacticsCoef, ei);
        }
        if (aux.hasEnd && aux.auxEndCoef != 0.0f) {
            auxEndGrad(h, aux.endClass, aux.auxEndCoef, ei);
        }
        if (headIndex >= 1) {
            Tensor &eiTensor = actorP[headIndex - 1]->e;
            eiTensor = Tensor(in, 1);
            for (std::size_t k = 0; k < in; k++) {
                eiTensor[k] = ei[k];
            }
            actorP.backwardFrom(headIndex - 1, state);
        }
    }

    /*
       [2026-12-18 §T2] 损失账本改成**加权 CE**：`(double)1.0f == 1.0` 逐位精确 ⇒
       `weight == 1.0f`（BC / DAgger 的全部既有路径）与改动前**逐位相同**。
       `weight != 1.0f` 时这就是 AWR 的目标函数值 Σ(w·CE)（见 awrLearnFromReplay）。
    */
    bcLossSum += (double)weight * ce;
    bcSampleCount++;
    bcSamples++;
    bcSparseSteps++;
    return BcOutcome::Sparse;
}

void RL::PPO::bcApplyGradients(float lr)
{
    /*
       ---- 稀疏 MoE 的负载均衡辅助损失: **只注入 actor** ----
       在线路径 (applyGradients) 会往两个网络都注入; BC 这一批 critic 根本没有
       前向, 它的门控批统计还是**上一批**(甚至是搜索/评测前向)的残留 —— 注进去
       等于用别的批的负载去推 critic 的路由, 而这一批的承诺是"critic 一个字节都
       不动"。批次总次数与门控概率和**没有**再乘一个批, 所以只在有样本时调它。

       顺序与在线路径一致 (批统计 -> 辅助梯度 -> 优化器); 调用方负责在批的开头
       `resetMoeBatchStats()`, 否则统计里会混进上一批的推理前向。
    */
    if (bcSampleCount > 0 && moeAuxCoef > 0.0f) {
        std::vector<ISparseMoE*> actorMoes = sparseMoeLayers(actorP);
        for (std::size_t i = 0; i < actorMoes.size(); i++) {
            actorMoes[i]->addAuxGradient(moeAuxCoef);
        }
    }

    /* 优化器只调 actor 的 (与在线路径同一个 rho/decay/裁剪口径) */
    if (trackGradNorm || gradClipMode != GRAD_CLIP_PER_TENSOR_UNIT_NORM) {
        actorGradNorm = actorP.gradNorm();
    }
    actorP.RMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
    /*
       [2026-12-18 §T5] 辅助头走**自己的**优化器 (同一个 lr/rho/clip 口径):
       它与 actorP 是两张网 (参数不共享), 所以必须各自更新一次 —— 只更新 actorP 的话
       辅助头永远停在初始化 (损失不降, 而"辅助任务没用"的结论就会被这个 bug 冒充)。
       `auxOppSamples == 0` (这一批没有辅助目标) 时**不动它** (与"整批跳过不动优化器"同一条纪律)。
    */
    if (auxOppHead_ && auxOppBatchCount > 0 && auxOpp_.size() > 0) {
        auxOpp_.RMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
    }
    if (auxEvalHead_ && auxEvalBatchCount > 0 && auxEval_.size() > 0) {
        auxEval_.RMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
    }
    if (auxTermEvalHead_ && auxTermEvalBatchCount > 0 && auxTermEval_.size() > 0) {
        auxTermEval_.RMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
    }
    if (auxDangerHead_ && auxDangerBatchCount > 0 && auxDanger_.size() > 0) {
        auxDanger_.RMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
    }
    if (auxTacticsHead_ && auxTacticsBatchCount > 0 && auxTactics_.size() > 0) {
        auxTactics_.RMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
    }
    if (auxEndHead_ && auxEndBatchCount > 0 && auxEnd_.size() > 0) {
        auxEnd_.RMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
    }
    auxOppBatchCount = 0;
    auxEvalBatchCount = 0;
    auxTermEvalBatchCount = 0;
    auxDangerBatchCount = 0;
    auxTacticsBatchCount = 0;
    auxEndBatchCount = 0;
    bcSteps++;

    /*
       损失账本: **只写 lastActorLoss** (BC 的批平均 CE)。
       `lastLoss` 是 critic 的 MSE, 这一批没有 critic 前向 —— 写它只会把界面曲线
       变成假数据 (与 accumulateGrad 那段"backward 之后读输出会恒为常数"是同一类
       教训: 一个与训练状态无关的读数比没有读数更坏)。
    */
    if (bcSampleCount > 0) {
        lastActorLoss = bcLossSum / (double)bcSampleCount;
    }
    bcLossSum = 0.0;
    bcSampleCount = 0;
}

/* ==================================================================
 *  [2026-12-18 §T2] AWR：Advantage-Weighted Regression
 *
 *    max_θ  E_{(s,π)~replay} [ w(s) · CE(π_target(s), π_θ(s|·)) ]
 *    w(s) = exp( clamp( (G(s) − V(s)) / β , −weightClip , +weightClip ) )
 *
 *  为什么 AWR 而不是 PPO 的 ratio/裁剪（本仓库的具体处境）：
 *    1. 回放池里既有"刚采的"也有几百轮前的样本，`oldProb` 早就不可信 ⇒
 *       ratio 的分子分母不同源，裁剪与 KL 都在跟一个假基准较劲；
 *    2. 我们**已经有**一条被 test_bc 的解析梯度闸门钉死的监督路径
 *       (`bcGradSparse`)，加权 CE 就是 `dlogit = w·(p − t)`（CE 对 logit 的导数
 *       乘常数），多一个乘号 ⇒ 数值风险几乎为零；
 *    3. 象棋的回报分布**和棋占大头**，PPO 的 GAE 在这些样本上优势≈0（学不到东西），
 *       AWR 的权重同样是 ≈1，但配合 §T3 的和棋稠密化奖励后，权重才有分辨力。
 *
 *  口径（逐条写死，读数按这个解释）：
 *    * 优势 A = `s.valueTarget − value(s.state)`：`valueTarget` 是 `commitEpisode`
 *      折现出来的 G（走子方视角），`value()` 是**同一个视角**的当前 V ⇒ 相减合法。
 *      ⚠ 这里**每个样本多一次 critic 前向**（AWR 必须知道 A）。这是 AWR 相对 BC 的
 *      固定成本：批大小 × epochs 次 critic 前向。
 *    * 权重端点必须打出来（规则 4 的同一条教训）：β 太小 ⇒ 全部样本挤在 ±clip，
 *      这时 AWR 退化成"只学最好与最坏的两撮"，`awrWeightMin/Max` 会立刻暴露它。
 *    * 没有完整合法集的样本**跳过并计数**（`awrSkippedNoLegal`）：权重无法在稠密
 *      口径里表达，静默按 1.0 学会让读数（批平均权重）变成一个假数。
 *    * `awrLossSum` = 本函数调用期间的 `bcLossSum` 增量 = Σ(w·CE)（`bcGradSparse`
 *      里的 `bcLossSum += (double)weight * ce`，`weight==1.0f` 时与改动前逐位相同）。
 *    * 优化器/裁剪/RMSProp 口径**完全复用** `bcApplyGradients`（只动 actor，只写
 *      `lastActorLoss`）⇒ AWR 不引入第二条数值路径。
 * ================================================================== */
bool RL::PPO::awrLearnFromReplay(std::size_t batchSize, int epochs, float lr,
                                 float beta, float weightClip)
{
    if (epochs <= 0 || batchSize == 0 || replay.size() < batchSize) {
        return false;
    }
    /* β 是"优势换算成指数权重"的温度：β ≤ 0 会让 exp 指数爆炸 ⇒ 退回 1.0 并继续 */
    if (!(beta > 1e-6f)) { beta = 1.0f; }
    /* 端点裁剪必须给：没有它，一条 A=+8 的样本就能给出 w=2981，把整批梯度带走 */
    if (!(weightClip > 0.0f)) { weightClip = 5.0f; }

    std::uniform_int_distribution<std::size_t> pick(0, replay.size() - 1);
    const double lossBefore = bcLossSum;
    const long long learnedBefore = awrSamples;
    /*
       [2026-12-19 §T24] 本批的权重/优势读数（批末覆盖写进 awrLast*）。
       判据: `awrLastAdvAbsMean` 与 `[awrLastWMin, awrLastWMax]` ——
       critic 越准 ⇒ |G−V| 越小 ⇒ w→1 ⇒ AWR 退化成无权重 BC（这正是"训 critic 反而变差"
       的候选机制，见 docs/tjong_style_training_2026_12.md §10.9）。
    */
    double bWMin = std::numeric_limits<double>::infinity();
    double bWMax = -std::numeric_limits<double>::infinity();
    double bWSum = 0.0;
    double bAdvAbsSum = 0.0;
    double bVSum = 0.0;
    double bGSum = 0.0;
    long long bCount = 0;
    /*
       [2026-12-18 §T2-fix] 价值回归要在**批尾**做, 但目标是批内每个样本各一份 ⇒
       循环里先把 (state, valueTarget) 记下来 (深拷贝 state, 因为 `Tensor` 赋值是深拷贝,
       而轨迹里的 state 不会被改写)。
    */
    std::vector<Tensor> criticStates;
    std::vector<float> criticTargets;
    if (awrTrainCritic) {
        criticStates.reserve(batchSize * (std::size_t)epochs);
        criticTargets.reserve(batchSize * (std::size_t)epochs);
    }

    resetMoeBatchStats();
    /*
       AWR 走 `bcGradSparse` 的逐样本反向路径 ⇒ **不开**延迟权重梯度
       （延迟是 `learnFromReplay` 的批口径优化，见那里的长注释；这里口径必须与 BC 一致）。
    */
    deferDWGrad() = false;

    for (int e = 0; e < epochs; e++) {
        for (std::size_t b = 0; b < batchSize; b++) {
            const std::size_t di = pickReplayIndex(pick);
            ReplaySample &s = replay[di];
            s.drawCount = (std::uint16_t)std::min<int>(65535, (int)s.drawCount + 1);
            noteDraw(s);
            /*
               合法集是加权的前提（见上面"口径"第三条）。`actionIdx` 空 = 这条样本
               没有可学目标（采样时被丢掉的），同样跳过。
            */
            if (!maskedTrainHead || s.legalIdx.empty() || s.actionIdx.empty()) {
                awrSkippedNoLegal++;
                continue;
            }
            /* A = G − V(s)，同一视角（走子方） */
            /*
               [2026-12-19 §T24] `awrAdvBaselineRate > 0` 时基线换成**不走 critic** 的
               EMA(ref)：`A = G − ref`，`ref` 在算出 A 之后才更新（同一批样本之间照样
               慢慢追 G，但不会像 V 那样"拟合上就塌")。默认 0 ⇒ 与改动前**逐位相同**。
            */
            const bool useRef = (awrAdvBaselineRate > 0.0f);
            const float vNow = useRef ? (float)awrRefV : value(s.state);
            const float adv = s.valueTarget - vNow;
            if (!std::isfinite((double)adv)) {
                awrSkippedNoLegal++;
                continue;
            }
            float x = adv / beta;
            if (x > weightClip) { x = weightClip; }
            if (x < -weightClip) { x = -weightClip; }
            const float w = (float)std::exp((double)x);

            /*
               [2026-12-18 §T5] 三个辅助任务与 AWR 在**同一次**更新里: 样本带了哪些目标
               就一起反传（同一个 h, 一次骨干反向）。三个系数全为 0 (默认) 时
               `aux.any() == false` ⇒ 与改动前**逐位相同**。
            */
            BcAuxTargets aux;
            /*
               [2026-12-19 §T6] 每个系数都乘上**退火因子** `auxCoefScale`（默认 1.0f ⇒
               逐位不变）。退到 0 时 `aux.any()` 变假 ⇒ 本次更新等价于"没开辅助"。
            */
            const float sc = auxCoefScale;
            if (auxOppHead_ && auxOppCoef != 0.0f && s.hasOppAux()) {
                aux.oppLegalIdx = &s.oppLegalIdx;
                aux.oppTargetIdx = &s.oppTargetIdx;
                aux.oppTargetProb = &s.oppTargetProb;
                aux.auxOppCoef = auxOppCoef * sc;
            }
            if (auxEvalHead_ && auxEvalCoef != 0.0f && s.hasPosEval) {
                aux.hasPosEval = true;
                aux.posEvalTarget = s.posEvalTarget;
                aux.auxEvalCoef = auxEvalCoef * sc;
            }
            if (auxTermEvalHead_ && auxTermEvalCoef != 0.0f && s.hasTermEval) {
                aux.hasTermEval = true;
                aux.termEvalTarget = s.termEvalTarget;
                aux.auxTermEvalCoef = auxTermEvalCoef * sc;
            }
            if (auxDangerHead_ && auxDangerCoef != 0.0f && s.hasDangerSoft()) {
                aux.hasDanger = true;
                aux.dangerMask = &s.myCellMask;
                aux.dangerTarget = s.dangerTarget;
                aux.auxDangerCoef = auxDangerCoef * sc;
            }
            if (auxTacticsHead_ && auxTacticsCoef != 0.0f && s.hasTactics) {
                aux.hasTactics = true;
                aux.tacticsClass = s.tacticsClass;
                aux.auxTacticsCoef = auxTacticsCoef * sc;
            }
            if (auxEndHead_ && auxEndCoef != 0.0f && s.hasEnd) {
                aux.hasEnd = true;
                aux.endClass = s.endClass;
                aux.auxEndCoef = auxEndCoef * sc;
            }
            const BcOutcome oc =
                aux.any() ? bcGradSparse(s.state, s.legalIdx, s.actionIdx, s.actionProb,
                                         w, aux)
                          : bcGradSparse(s.state, s.legalIdx, s.actionIdx, s.actionProb, w);
            if (oc != BcOutcome::Sparse) {
                /* 目标落空 / 无稀疏头: `bcGradSparse` 内部已计数，这里不再计一次权重 */
                continue;
            }
            if (awrSamples == 0) {
                awrWeightMin = (double)w;
                awrWeightMax = (double)w;
            } else {
                if ((double)w < awrWeightMin) { awrWeightMin = (double)w; }
                if ((double)w > awrWeightMax) { awrWeightMax = (double)w; }
            }
            awrWeightSum += (double)w;
            awrSamples++;
            /* [2026-12-19 §T24] 本批读数（覆盖写, 不是累计） */
            if ((double)w < bWMin) { bWMin = (double)w; }
            if ((double)w > bWMax) { bWMax = (double)w; }
            bWSum += (double)w;
            bAdvAbsSum += (double)std::fabs(adv);
            bVSum += (double)vNow;
            bGSum += (double)s.valueTarget;
            bCount++;
            if (useRef) {
                /* EMA 基线更新在**算完 A 之后**（本样本不参与自己的基线） */
                if (awrRefVCount == 0) {
                    awrRefV = (double)s.valueTarget;
                } else {
                    awrRefV = (1.0 - (double)awrAdvBaselineRate) * awrRefV
                              + (double)awrAdvBaselineRate * (double)s.valueTarget;
                }
                awrRefVCount++;
            }
            /* [§T2-fix] 记一份价值回归的目标 (批尾统一做; 目标 = 折现回报, 与在线口径一致) */
            if (awrTrainCritic) {
                criticStates.push_back(s.state);
                criticTargets.push_back(s.valueTarget);
            }
        }
    }
    awrLossSum += (bcLossSum - lossBefore);
    /*
       一条样本都没学到 (全是"没有完整合法集"被跳过) 时**不调优化器**: RMSProp 即使
       拿到的梯度恒为 0 也会走一步 (v 衰减 + 权重衰减), 那等于用一条空批改权重 ——
       而 `bcSteps` (优化器步数) 会跟着涨, 面板上看起来"学了一轮"。这正是本工程最忌讳
       的"读数与事实不符"。读数: `awrSkippedNoLegal == batchSize×epochs && awrSamples 不变`.
    */
    if (awrSamples > learnedBefore) {
        finalizeMoeBatch();
        bcApplyGradients(lr);
        /*
           [2026-12-18 §T2-fix] **价值头也要学**（详见 ppo.h 的说明）：只用 `bcGradSparse`
           + `bcApplyGradients` 的话 critic 一个字节都不动, 而 AWR 的权重 `exp((G−V)/β)`
           全靠 V —— 于是优势永远来自一个冻结的价值头。
           顺序: 批尾（此时本批的 `A` 都已经用**更新前**的 V 算完了）。
        */
        if (awrTrainCritic) {
            for (std::size_t i = 0; i < criticStates.size(); i++) {
                valueGrad(criticStates[i], criticTargets[i]);
            }
            valueApplyGradients(lr);
        }
        awrSteps++;   /* [§T2-fix] 报告用: 这一支的优化器步数 (bcSteps 那一族之外) */
    }
    /* [2026-12-19 §T24] 本批读数落盘（覆盖写；bCount==0 时保持上一批的值不动） */
    if (bCount > 0) {
        awrLastWMin = bWMin;
        awrLastWMax = bWMax;
        awrLastWMean = bWSum / (double)bCount;
        awrLastAdvAbsMean = bAdvAbsSum / (double)bCount;
        awrLastVMean = bVSum / (double)bCount;
        awrLastGMean = bGSum / (double)bCount;
        awrLastCount = bCount;
    }
    /*
       批账本清零（与 `learnFromReplay` / `bcApplyGradients` 同一约定）：`bcLossSum` 已由
       `bcApplyGradients` 复位；`awr*` 是**累计**读数，故意不清 —— 训练循环在每轮打印后
       自己取差分。
    */
    return true;
}

/* ==================================================================
 *  [2026-11 V1] 价值头的监督 —— 只动 critic (与 BC"只动 actor"互为镜像)
 *
 *  为什么必须有这一对入口 (而不是"拿 accumulateGradSparse 再加个 lr=0 的 actor"):
 *    `accumulateGradSparse` 会**同时**建策略项与价值项的梯度, 把 actor 的 lr 设 0 也
 *    救不回来 —— 共享口径下两份梯度会相加后一起进骨干 (那是联合训练), 分离口径下
 *    actor 的梯度虽然被 lr=0 冻住, 但"这一批改过 actor 的优化器状态"这件事仍然发生
 *    (RMSProp 的 v 状态会变), 于是"actor 一个字节都不动"这条承诺就只剩字面意思了。
 *    所以把 critic 那一段**单独摘出来**, 让它成为一条**可断言**的性质。
 *
 *  与 BC 的两处刻意对称性:
 *    1. BC 不碰 critic (没有前向/反向/诊断/账本)  <->  this 不碰 actor;
 *    2. BC 只写 `lastActorLoss`                   <->  this 只写 `lastLoss`。
 *    `criticDiag` 是**在线路径**的诊断账本 (它记的是"搜索采集到的回报有多少被夹住"),
 *    监督样本没有那个语义 ⇒ 这里不去污染它。
 * ================================================================== */

void RL::PPO::valueGrad(const Tensor &state, float valueTarget)
{
    /*
       ---- 0) 目标必须先夹好、且必须是有限数 ----
       顺序与在线路径一致 (ppo.h 的 clampValue): 先夹到 ±clampValue。默认 2.0 对
       [−1, 1] 的监督目标不起作用, 但"两条路夹法一致"比省一次比较重要。
       非有限值**丢弃并计数**: 一个 NaN 目标会静默污染整片价值头权重 —— 这种事故
       在本工程里出现过 (见 chinesechess/docs/sac_critic_diagnosis_2026_09.md 的同类推导)。
    */
    if (!std::isfinite((double)valueTarget)) {
        valueTargetSkips++;
        return;
    }
    const double vt = (clampValue > 0.0f)
                          ? (double)std::min(std::max(valueTarget, -clampValue), clampValue)
                          : (double)valueTarget;

    if (sharedTrunk_) {
        /*
           共享口径: 先跑骨干拿到 h, 读价值 (反向会清输出, 所以数值要在反向之前读),
           然后**只**反到价值头。
           ⚠ 这里刻意**不**调 `backwardTrunk`: 骨干与策略头是 actor, 反进骨干就等于
             偷偷改了策略 —— "只训价值头"这条承诺会当场变成假的。代价 (刻意的取舍):
             价值头在一片**冻结的 h** 上学。见 ppo.h 那段说明。
           也不调 `backwardThink`: 思考头的自监督目标来自"本轮目标", 监督口径没有它。
        */
        sharedTrunk_->forwardTrunk(state);
        const double v = (double)sharedTrunk_->valueFromTrunk();
        const double err = v - vt;
        std::vector<float> dhUnused;
        sharedTrunk_->backwardValue((float)vt, dhUnused);   /* dhUnused 刻意丢弃 = 不进骨干 */
        valueLossSum += err * err;
    } else {
        /* 分离口径: critic 是一张独立的网 ([骨干] -> Tanh(h) -> Linear(1)) */
        Tensor &v = critic.forward(state);
        const double err = (double)v[0] - vt;
        Tensor target(1, 1);
        target[0] = (float)vt;
        Tensor mseLoss = Loss::MSE::df(v, target);
        critic.backward(state, mseLoss);
        valueLossSum += err * err;
    }
    valueSampleCount++;
    valueSamples++;
}

void RL::PPO::valueApplyGradients(float lr)
{
    /*
       空批 = **什么都不做** (包括不调优化器)。
       理由与 bcApplyGradients 的空批纪律同源: RMSProp 会读该层的 `g` (上一批留下的),
       空批时调它等于把上一次的更新再做一遍。批边界由调用方控制。
    */
    if (valueSampleCount == 0) {
        return;
    }

    if (sharedTrunk_) {
        /* 只有价值头动 —— 骨干/策略头/from 头/思考头一个都不碰 */
        sharedTrunk_->valueRMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
    } else {
        /*
           MoE 辅助损失: **只注入 critic 自己的稀疏 MoE**。
           actor 侧这一批根本没有前向, 它的门控批统计是别的批的残留 —— 注进去等于用
           别人的负载去推 actor 的路由 (bcApplyGradients 里记的是同一条账, 方向相反)。
        */
        if (moeAuxCoef > 0.0f) {
            std::vector<ISparseMoE*> criticMoes = criticSideMoes();
            for (std::size_t i = 0; i < criticMoes.size(); i++) {
                criticMoes[i]->addAuxGradient(moeAuxCoef);
            }
        }
        critic.RMSPropMode(lr, 0.9f, weightDecay, gradClipMode, gradClipNorm);
    }
    valueSteps++;

    /*
       损失账本: 只写 `lastLoss` (critic 的 MSE)。
       这一条正是"把界面那条曲线从假数据变成真数据"的改动 —— 历史上 BC 期间
       `lastLoss` 一直是初始 NaN/常数, 面板上看起来像"训练没跑起来"。
    */
    lastLoss = valueLossSum / (double)valueSampleCount;
    valueLossSum = 0.0;
    valueSampleCount = 0;
}

/* ================== GPU 学习路径（opt-in）==================
   "MoE 骨干 + Tanh + 头" 这个三段结构才走设备；其它结构 / 设备不可用 / 批太大一律返回 false，
   调用方回退 CPU 逐样本路径。梯度回读后仍调**同一个** `applyGradients(lr)`，
   所以裁剪（逐张量单位范数）、权重衰减、辅助负载损失的注入顺序都与 CPU 一致。

   为什么这么切：实测（chinesechess/docs/…§3.2 ㉙–㊱）证明收益全部来自"把样本攒成批"，
   单样本上设备一定更慢；而 `learnFromReplay` 正好天然是批语义。
   `maskedTrainHead` 的稀疏路径不适用 —— 但那条路要求 `sparseOutputSupported()`
   （= 末层 `supportsSparseLogits() && subsetSoftmax()`），`Layer<Softmax>` 不满足，
   所以这条链在生产里本来就走**稠密 CE**（见 ppo.cpp:1359 的兜底分支）。 */
#if defined(CHESS_ENABLE_OPENCL)
namespace
{
constexpr std::size_t kGpuDf = 360;      /* TransformerBlock<15, 360, true> 的 d_ff */
constexpr std::size_t kGpuHeads = 15;

using GpuMoe15 = RL::SparseMoE<RL::TransformerBlock<15, 360, true>, 4, 1>;

struct Head3
{
    GpuMoe15 *moe = nullptr;
    RL::iFcLayer *tanhL = nullptr;
    RL::iFcLayer *head = nullptr;
};

/* 认出 "MoE → Tanh → 头" 三段结构；不是就返回 false（→ 回退 CPU）。 */
bool detect3(RL::Net &net, Head3 &out)
{
    if (net.size() != 3) { return false; }
    out.moe = dynamic_cast<GpuMoe15 *>(net[0]);
    out.tanhL = dynamic_cast<RL::iFcLayer *>(net[1]);
    out.head = dynamic_cast<RL::iFcLayer *>(net[2]);
    return out.moe != nullptr && out.tanhL != nullptr && out.head != nullptr;
}
}  // namespace

struct RL::PPO::GpuLearnState
{
    gpu::HeadTrainer actor, critic;
    std::size_t batch = 0;
    bool built = false;
    std::vector<float> states, targets, values;
};
#endif  // CHESS_ENABLE_OPENCL

bool RL::PPO::syncGpuWeightsToHost()
{
#if !defined(CHESS_ENABLE_OPENCL)
    return false;
#else
    if (!gpuState_ || !gpuState_->built) { return false; }
    Head3 a, c;
    if (!detect3(actorP, a) || !detect3(critic, c)) { return false; }
    GpuLearnState &st = *gpuState_;
    bool ok = gpu::downloadMoEWeights(st.actor.moe(), *a.moe);
    ok = ok && gpu::downloadMoEWeights(st.critic.moe(), *c.moe);
    ok = ok && st.actor.head().readWeights(0, a.tanhL->w.data(), a.tanhL->b.data());
    ok = ok && st.actor.head().readWeights(1, a.head->w.data(), a.head->b.data());
    ok = ok && st.critic.head().readWeights(0, c.tanhL->w.data(), c.tanhL->b.data());
    ok = ok && st.critic.head().readWeights(1, c.head->w.data(), c.head->b.data());
    return ok;
#endif
}

bool RL::PPO::predictBatchGpu(const float *states, std::size_t count, float *out)
{
#if !defined(CHESS_ENABLE_OPENCL)
    (void)states; (void)count; (void)out;
    return false;
#else
    if (!gpuState_ || !gpuState_->built || states == nullptr || out == nullptr) { return false; }
    if (count != gpuState_->batch) { return false; }   /* 批大小在建链时烘焙进每层缓冲 */
    return gpuState_->actor.predict(states, out);
#endif
}

bool RL::PPO::learnFromReplayGpu(std::size_t batchSize, int epochs, float lr)
{
#if !defined(CHESS_ENABLE_OPENCL)
    (void)batchSize; (void)epochs; (void)lr;
    return false;
#else
    /* 诊断：`CHESS_GPU_TRACE=1` 时把"为什么没走设备"打到 stderr（回退是静默的，必须能查）。 */
    const bool gpuTrace = std::getenv("CHESS_GPU_TRACE") != nullptr;
    auto bail = [&](const char* why) {
        if (gpuTrace) { std::fprintf(stderr, "[gpu-learn] 回退 CPU：%s\n", why); }
        /* [2026-11 Q5] 回退原因**必须留下读数**: 这条路径以前是静默的, 于是"为什么没变快"
           无从查起; 而且回退意味着口径换了一套 (稠密 CE vs masked + 裁剪)。 */
        gpuBailReason_ = why;
        return false;
    };
    /*
       ---- [2026-11 Q5] 口径闸门: 只在"设备路径与 CPU 路径学同一件事"时才走设备 ----
       设备批训练的输入是 `state + 稠密 8100 维 target`, 没有 legalIdx / oldProb 的位置。
       所以下面两条一旦成立, 走设备就等于**偷偷换了一个学习问题**:
         * 池里有 masked 样本 (带 legalIdx) ⇒ CPU 走"合法列 softmax (Z≡1)", 设备只能走全量;
         * 池里有带 oldProb 的样本 ⇒ CPU 走"裁剪代理目标", 设备只有纯交叉熵。
       生产配置 (maskedTrainHead=true、采样时都存 oldProb) 两条都成立 ⇒ **回退 CPU**。
       代价与取舍写在 ppo.h 的同一节里 (训练慢 ~1.9×, 但不再有口径分歧)。
    */
    if (maskedTrainHead && replayMasked_ > 0) {
        return bail("池里有 masked 样本 (带 legalIdx) —— 设备路径只支持全量 8100 softmax");
    }
    if (clipEps > 0.0f && replayWithRatio_ > 0) {
        return bail("池里有带 oldProb 的样本 (信任域) —— 设备路径不做 ratio 裁剪");
    }
    if (sharedTrunk_) { return bail("sharedTrunk_"); }
    if (!gpu::probe().available) { return bail("设备不可用"); }
    if (batchSize == 0 || batchSize > 512) { return bail("batchSize 越界"); }
    Head3 a, c;
    if (!detect3(actorP, a)) { return bail("actor 不是 MoE→Tanh→头 三段"); }
    if (!detect3(critic, c)) { return bail("critic 不是 MoE→Tanh→头 三段"); }
    if ((int)stateDim <= 0 || (int)actionDim <= 0) { return bail("维度非法"); }
    /* 维度自检：MoE 的门控是 (4 × d_model)——用它确认 d_model == stateDim，
       再用两个头的权重规模确认 "hiddenDim → actionDim / 1"。 */
    if (a.moe->wg.numel() != (std::size_t)4 * (std::size_t)stateDim) { return bail("gate 形状不符（d_model≠stateDim?）"); }
    if (c.moe->wg.numel() != (std::size_t)4 * (std::size_t)stateDim) { return bail("critic gate 形状不符"); }
    /* hiddenDim 在 PPO 里没存成员（只在构造时用来建层），这里从头层的形状反推并校验 */
    if (a.tanhL->w.numel() % (std::size_t)stateDim != 0) { return bail("tanh 层形状不符"); }
    const std::size_t hid = a.tanhL->w.numel() / (std::size_t)stateDim;
    if (hid == 0 || hid > 4096) { return false; }
    if (a.head->w.numel() != hid * (std::size_t)actionDim) { return bail("actor 头形状不符"); }
    if (c.tanhL->w.numel() != (std::size_t)stateDim * hid) { return bail("critic tanh 形状不符"); }
    if (c.head->w.numel() != hid) { return bail("critic 头形状不符"); }

    /* ---- 建链（首次 / 批大小变化时重建）---- */
    if (!gpuState_) { gpuState_ = std::make_shared<GpuLearnState>(); }
    GpuLearnState &st = *gpuState_;
    if (!st.built || st.batch != batchSize) {
        const gpu::DeviceTB::Spec block{(std::size_t)stateDim, kGpuDf, kGpuHeads};
        gpu::HeadTrainer::Spec as;
        as.experts = 4;
        as.block = block;
        as.head = {{(std::size_t)stateDim, hid, gpu::Act::Tanh, true},
                   {hid, (std::size_t)actionDim, gpu::Act::Softmax, true}};
        as.batch = batchSize;
        gpu::HeadTrainer::Spec cs = as;
        cs.head.back() = {hid, 1, gpu::Act::Linear, true};

        bool ok = st.actor.build(as) && st.critic.build(cs);
        ok = ok && gpu::uploadMoEWeights(st.actor.moe(), *a.moe);
        ok = ok && gpu::uploadMoEWeights(st.critic.moe(), *c.moe);
        ok = ok && gpu::uploadFcLayerWeights(st.actor.head(), 0, a.tanhL->w.data(), a.tanhL->b.data());
        ok = ok && gpu::uploadFcLayerWeights(st.actor.head(), 1, a.head->w.data(), a.head->b.data());
        ok = ok && gpu::uploadFcLayerWeights(st.critic.head(), 0, c.tanhL->w.data(), c.tanhL->b.data());
        ok = ok && gpu::uploadFcLayerWeights(st.critic.head(), 1, c.head->w.data(), c.head->b.data());
        if (!ok) { st.built = false; return false; }
        st.actor.setMoeAuxCoef(moeAuxCoef);
        st.critic.setMoeAuxCoef(moeAuxCoef);
        st.batch = batchSize;
        st.states.assign(batchSize * (std::size_t)stateDim, 0.0f);
        st.targets.assign(batchSize * (std::size_t)actionDim, 0.0f);
        st.values.assign(batchSize, 0.0f);
        st.built = true;
    }

    /* ---- 攒批 + 逐 epoch 累加（设备侧）---- */
    bool ok = st.actor.beginStep() && st.critic.beginStep();
    if (!ok) { return false; }
    std::uniform_int_distribution<std::size_t> pick(0, replay.size() - 1);
    double ceSum = 0.0, mseSum = 0.0;
    for (int e = 0; e < epochs && ok; e++) {
        std::fill(st.states.begin(), st.states.end(), 0.0f);
        std::fill(st.targets.begin(), st.targets.end(), 0.0f);
        for (std::size_t b = 0; b < batchSize; b++) {
            const std::size_t drawIdx = pickReplayIndex(pick);
        const ReplaySample &s = replay[drawIdx];
        /* [2026-11 D7] 每样本抽取次数 (只在 reuseCap>0 时被抽样器读取) */
        replay[drawIdx].drawCount =
            (std::uint16_t)std::min<int>(65535, (int)replay[drawIdx].drawCount + 1);
            /* [2026-11 D0.1] 设备路径也在抽样本 ⇒ 同一个计数入口 (见 PPO::noteDraw) */
            noteDraw(s);
            for (int i = 0; i < stateDim; i++) {
                st.states[b * (std::size_t)stateDim + (std::size_t)i] = s.state[(std::size_t)i];
            }
            for (std::size_t k = 0; k < s.actionIdx.size(); k++) {
                const int ai = s.actionIdx[k];
                if (ai >= 0 && ai < actionDim) {
                    st.targets[b * (std::size_t)actionDim + (std::size_t)ai] = s.actionProb[k];
                }
            }
            st.values[b] = s.valueTarget;
        }
        double ce = 0.0, mse = 0.0;
        ok = st.actor.accumulateCE(st.states.data(), st.targets.data(), &ce, nullptr, e > 0);
        ok = ok && st.critic.accumulateMSE(st.states.data(), st.values.data(), &mse, e > 0);
        if (ok) { ceSum += ce; mseSum += mse; }
    }
    if (!ok) { return false; }   /* 还没有动过 g / loss 统计 ⇒ 回退安全 */

    /* **梯度不回读**：优化器就在设备上，主机侧不需要 g。
       （回读 390 个张量 = 390 次阻塞读 ≈ 1.5 s/步，正是把加速吃到 1× 的元凶。） */
    if (!ok) { return false; }

    /* ---- 收尾：**优化器跑在设备上**（逐张量裁剪 + 权重衰减，已验证与生产
       `RMSPropMode(GRAD_CLIP_PER_TENSOR_UNIT_NORM)` 等价 3.67e-08）----
       主机侧只需要两件事：① 把 `g` 清零（下一步回读是覆盖写，不清就会重复累加）；
       ② 记账（lastLoss / learningSteps）。
       "清零 + 不动权重"用一个技巧：`RMSProp(lr=0, rho=1, decay=0, clipGrad=false)`
       —— rho=1 ⇒ v 不变、lr=0 ⇒ w 不变、decay=0 ⇒ 无衰减，而末尾的 `g.zero()` 照常执行。 */
    batchActorLossSum += ceSum;
    batchLossSum += mseSum;
    batchLossCount += (std::size_t)epochs * batchSize;
    resetMoeBatchStats();

    if (!st.actor.applyAuxGradient()) { return false; }
    if (!st.critic.applyAuxGradient()) { return false; }
    if (!st.actor.applyUpdate(lr, 0.9f, 1e-9f, 0.001f, true)) { return false; }
    if (!st.critic.applyUpdate(lr, 0.9f, 1e-9f, 0.001f, true)) { return false; }

    if (batchLossCount > 0) {
        lastLoss = batchLossSum / (double)batchLossCount;
        lastActorLoss = batchActorLossSum / (double)batchLossCount;
    }
    batchLossSum = 0.0;
    batchActorLossSum = 0.0;
    batchLossCount = 0;
    learningSteps++;
    /* [2026-11 D0.1] 读数: 这一次更新真的走了设备路径 (供 R / 口径一致性判读) */
    gpuLearnSteps_++;

    /* 权重同步是**可选**的：默认不每步下载（设备是权威副本），
       主机需要时调 `syncGpuWeightsToHost()`（实测每步下载 152 MB 会把收益吃光 ——
       390 次阻塞回读 ≈ 1.5 s，因为每次回读都要刷一次队列）。 */
    if (!gpuSyncEachStep_) { return true; }
    bool okD = gpu::downloadMoEWeights(st.actor.moe(), *a.moe);
    okD = okD && gpu::downloadMoEWeights(st.critic.moe(), *c.moe);
    okD = okD && st.actor.head().readWeights(0, a.tanhL->w.data(), a.tanhL->b.data());
    okD = okD && st.actor.head().readWeights(1, a.head->w.data(), a.head->b.data());
    okD = okD && st.critic.head().readWeights(0, c.tanhL->w.data(), c.tanhL->b.data());
    okD = okD && st.critic.head().readWeights(1, c.head->w.data(), c.head->b.data());
    return okD;
#endif  // CHESS_ENABLE_OPENCL
}
/* ------------------------------------------------------------------
 *  [2026-11 D0.1] 池年龄分位数
 *
 *  直方图桶 b 的含义: 年龄 ∈ [2^(b-1), 2^b - 1] (b = 0 ⇒ 年龄恰好 0)。
 *  所以分位数只能报**桶上界** `2^b - 1` —— 它是"不超过这么多条入池样本"的保守读数,
 *  刻意不做线性插值: 插值会让这个数看起来比它实际的分辨力更精细 (桶宽是 2 倍关系),
 *  而本工程的惯例是"读数宁可粗, 不许假装精确"。
 * ------------------------------------------------------------------ */
double RL::PPO::ageQuantile(double q) const
{
    long long total = 0;
    for (int i = 0; i < kReplayAgeBuckets; i++) { total += ageHist_[i]; }
    if (total <= 0) { return 0.0; }
    if (q < 0.0) { q = 0.0; }
    if (q > 1.0) { q = 1.0; }
    const double target = q * (double)total;
    long long cum = 0;
    for (int b = 0; b < kReplayAgeBuckets; b++) {
        cum += ageHist_[b];
        if ((double)cum >= target) {
            return (b == 0) ? 0.0 : (double)((1LL << b) - 1);
        }
    }
    return (double)((1LL << (kReplayAgeBuckets - 1)) - 1);
}

/* ------------------------------------------------------------------
 *  [2026-11 D3] 抽样下标的唯一入口
 *
 *  `pickAll` 由调用方在循环外构造好 (`uniform_int_distribution(0, replay.size()-1)`),
 *  **默认路径原样用它** —— 于是"抽取次数 × 随机流消耗"与改动前完全一致, 同 seed 的
 *  抽样序列逐位相同。两段抽样只在真的打开时才走, 且那时本来就换了分布 (不是回归)。
 * ------------------------------------------------------------------ */
std::size_t RL::PPO::nextReplayIndex(std::uniform_int_distribution<std::size_t> &pickAll)
{
    const std::size_t n = replay.size();
    if (n == 0) { return 0; }
    /* ---- 关闭态: 与改动前逐位相同 (一次 pickAll) ---- */
    if (recentShare >= 1.0f || recentWindow == 0 || recentWindow >= n) {
        return pickAll(Random::engine);
    }
    const std::size_t win = recentWindow;
    std::uniform_real_distribution<float> coin(0.0f, 1.0f);
    if (coin(Random::engine) < recentShare) {
        std::uniform_int_distribution<std::size_t> pickWin(n - win, n - 1);
        recentDraws_++;
        return pickWin(Random::engine);
    }
    std::uniform_int_distribution<std::size_t> pickTail(0, n - win - 1);
    return pickTail(Random::engine);
}

std::size_t RL::PPO::pickReplayIndex(std::uniform_int_distribution<std::size_t> &pickAll)
{
    /*
       默认口径 (infoWeight==0 且 reuseCap==0): 第一次尝试就返回, **一次额外随机数都不消耗**
       ⇒ 与改动前的 nextReplayIndex 逐位相同 (可以由同一 seed 的读数对账)。
    */
    if (infoWeight <= 0.0f && reuseCap <= 0) {
        return nextReplayIndex(pickAll);
    }
    const std::size_t n = replay.size();
    if (n == 0) { return 0; }
    const float wMax = 1.0f + infoWeight;
    std::uniform_real_distribution<float> coin(0.0f, 1.0f);
    for (int attempt = 0; attempt < 8; attempt++) {
        const std::size_t i = nextReplayIndex(pickAll);
        if (i >= n) { return i; }          /* 防御: 抽样器不该越界 */
        if (infoWeight > 0.0f) {
            infoPickAttempts_++;
            /*
               ⚠ 两件事都必须对, 否则这个开关会"看起来在动、其实没效果":
               1. 权重在**抽取时**按槽位里当前的 `valueTarget` 算 (入库时目标还没回填);
               2. 归一化用**池内 |target| 的跑动最大值**, 而不是 1+W —— 本工程的
                  |target| 只有 0.1~0.3 量级, 用 1+W 当分母会让权重几乎恒等于 1
                  (实测: 拒绝 43.1% 之后抽样均值 0.116 → 0.106, 等于白扔预算)。
            */
            const float denom = (infoMaxAbsTarget_ > 1e-6f) ? infoMaxAbsTarget_ : 1.0f;
            const float w = 1.0f + infoWeight * std::fabs(replay[i].valueTarget) / denom;
            if (w < wMax) {
                const float u = coin(Random::engine);
                if (u * wMax >= w) {       /* 拒绝概率 = 1 − w/wMax */
                    infoRejects_++;
                    continue;
                }
            }
        }
        if (reuseCap > 0 && replay[i].drawCount >= (std::uint16_t)reuseCap) {
            capSkips_++;
            continue;
        }
        return i;
    }
    /*
       重试 8 次仍被拒 ⇒ 约束太紧 (池太小 / 上限太低)。退回**无约束**抽样:
       宁可少守一条约束, 也不要让训练看起来"卡住" (那比报错更难查)。
    */
    return nextReplayIndex(pickAll);
}

/* ------------------------------------------------------------------
 *  [2026-11 D5] 用**当前** actor 重算一条样本的 p_old
 *
 *  口径必须与 `learnFromReplay` 里的 probs 完全一致 (`actionMasked`: 合法集上归一,
 *  Z ≡ 1) —— 两边口径不同的话 ratio 会带一个常数因子, 裁剪阈值就失去意义
 *  (本工程在 oldProb 的采集段记过同一条)。
 *  取不到 (没有合法集 / 稀疏头不可用) 时**原样保留**: 宁可继续用旧的分母,
 *  也不能写入一个长度/口径不符的东西 (那会把梯度方向弄反且不报错)。
 * ------------------------------------------------------------------ */
void RL::PPO::refreshOldProbOf(ReplaySample &s)
{
    if (s.legalIdx.empty()) { return; }
    std::vector<float> p;
    if (!actionMasked(s.state, s.legalIdx, p)) { return; }
    if (p.size() != s.legalIdx.size()) { return; }
    s.oldProb = p;
    refreshes_++;
}

bool RL::PPO::learnFromReplay(std::size_t batchSize, int epochs, float lr)
{
    if (epochs <= 0 || batchSize == 0 || replay.size() < batchSize) {
        return false;
    }
    /* 设备路径优先（opt-in）：成功就直接返回；失败则下面的 CPU 逐样本路径照常跑。
       ⚠ 设备路径**只在把梯度回读进 g 之后**才可能返回 true，所以"失败即回退"是安全的：
       它失败时不会改动 g 与本批的 loss 统计（见 learnFromReplayGpu 的实现）。 */
    lastLearnUsedGpu_ = false;
    /*
       [2026-12-24 P11] 批内标准化只在 CPU 那条逐样本路径里实现 (它要"先预抽一批、
       算统计量、再累积"), GPU 批路径没有这一步 ⇒ 开着它的时候**直接跳过 GPU 路径**,
       而不是让 GPU 路径悄悄用未标准化的 A。
    */
    if (gpuLearn_ && !ppoAdvNormalizeBatch && learnFromReplayGpu(batchSize, epochs, lr)) {
        lastLearnUsedGpu_ = true;
        return true;
    }

    Tensor state((std::size_t)stateDim, 1);
    Tensor target((std::size_t)actionDim, 1);
    /* 有放回采样, 与 rl/dqn.cpp 的 learn() 同一做法 */
    std::uniform_int_distribution<std::size_t> pick(0, replay.size() - 1);

    /*
       [2026-12-23] **加长 critic 更新周期**: `ppoCriticEvery = K > 1` 时, critic 每 K 个
       优化器步才更一次 (本批的 critic 前向/反向整段跳过 ⇒ 不累积梯度 ⇒ applyGradients
       对它等于空转; actor 那一支照旧每步都更)。
       为什么是"按批"决定而不是"按样本": critic 的梯度是这一批所有样本的和, 只在批级别
       才存在"这一步更不更它"这个选择; 按样本切会让同一批里一半样本的方向没有 V 的影子。
       ⚠ 默认 `ppoCriticEvery = 1` ⇒ 这个开关一字节都不改 (逐位不变)。
    */
    if (ppoCriticEvery > 1) {
        criticUpdateThisBatch_ = ((criticBatchSerial_ % (long long)ppoCriticEvery) == 0);
    } else {
        criticUpdateThisBatch_ = true;
    }
    criticBatchSerial_++;
    if (criticUpdateThisBatch_) { ppoCriticTaken_++; } else { ppoCriticSkipped_++; }

    resetMoeBatchStats();
    /*
       [2026-12] **打开延迟权重梯度**（只在本批有效；批尾 `flushDeferredGradAll()`
       一次性刷进 g.w* 并复位）。不打开时（默认）MHA 的 backward 走原来的逐样本
       `g.w += d·xᵀ`，行为逐位相同。
       `CHESS_DEFER_DW=0` 可强制关掉（对齐旧口径 / 排查用）。
    */
    {
        static const bool kDeferEnabled = []() {
            const char *v = std::getenv("CHESS_DEFER_DW");
            return !(v != nullptr && *v == '0');
        }();
        /* [2026-12 P8] 共享 trunk 口径也能开（`SharedTrunkNet` 现在有 flush 转发） */
        deferDWGrad() = kDeferEnabled;
    }
    /*
       每个 epoch **重新抽** batchSize 条 (注意 `pick` 在内层循环里), 所以一次更新看到
       的是 batchSize×epochs 条经验, 而优化器只在最后调一次。
       两种写法要分清:
         * 现在这种 (每遍抽新样本) —— 等于把批放大 epochs 倍;
         * "把同一批重复过 N 遍" —— 批内权重不变, 第 N 遍的梯度与第 1 遍逐位相同,
           而 clipGrad 会把这个纯倍数归一掉, 于是对更新方向**毫无影响**, 只是白烧算力。
    */
    for (int e = 0; e < epochs; e++) {
        /*
           ================================================================
            [2026-12-24 P11] **批内标准化** (默认关 ⇒ 与改动前逐位相同)
           ================================================================
           这一批先进"预抽"一遍 (顺序与原来完全一致: 本循环原本就是每步画一个数),
           算出**这一批**的 mean/sd, 再按它把每条样本的 A 拉成 (A−mean)/sd。
           只有 `ppoAdvNormalizeBatch` 打开时才预抽; 关着的时候批量索引就是空向量,
           下面的循环照旧"抽一条、学一条" —— 默认路径一个字节都不变。

           统计量只算 `sampledAction >= 0` 的样本 (那才是真 PPO 会用到 A 的那些条);
           参与条数记在 `ppoAdvBatchSamples_` (读它才知道"空批/退化批"有没有发生)。
           ================================================================
        */
        std::vector<std::size_t> batchIdx;
        double advMean = 0.0, advSd = 1.0;
        if (ppoAdvNormalizeBatch) {
            batchIdx.resize(batchSize);
            double sum = 0.0, sumSq = 0.0;
            long long cnt = 0;
            for (std::size_t b = 0; b < batchSize; b++) {
                batchIdx[b] = pickReplayIndex(pick);
                const ReplaySample &pre = replay[batchIdx[b]];
                if (pre.sampledAction < 0) { continue; }   /* 这条不会用到 A */
                sum += (double)pre.advantage;
                sumSq += (double)pre.advantage * (double)pre.advantage;
                cnt++;
            }
            if (cnt > 0) {
                advMean = sum / (double)cnt;
                const double var = sumSq / (double)cnt - advMean * advMean;
                advSd = (var > 1e-12) ? std::sqrt(var) : 1.0;
            }
            ppoAdvBatchBatches_++;
            ppoAdvBatchSamples_ += cnt;
            ppoAdvBatchMeanSum_ += advMean;
            ppoAdvBatchSdSum_ += advSd;
        }
        for (std::size_t b = 0; b < batchSize; b++) {
            const std::size_t drawIdx2 = ppoAdvNormalizeBatch ? batchIdx[b]
                                                             : pickReplayIndex(pick);
        ReplaySample &s = replay[drawIdx2];
        /* [2026-11 D7] 同上: 逐样本抽取次数 (默认口径下两个计数器都不参与决策) */
        s.drawCount = (std::uint16_t)std::min<int>(65535, (int)s.drawCount + 1);
            /*
               [2026-11 D5] 可选: 用当前 actor 刷新这条样本的 p_old。
               ⚠ 位置必须是"采样之后、累积梯度之前": 累积那一步自己会做一次前向,
               所以这里多出来的前向不会污染它要用的 cache。
            */
            if (refreshOldProb) { refreshOldProbOf(s); }
            /* [2026-11 D0.1] 数据利用读数 (纯计数, 不改抽样; 与 GPU 路径共用一个入口) */
            noteDraw(s);
            state = s.state;
            /*
               R2: 样本带完整合法集时走稀疏口径 (不建 8100 维稠密目标, 也不做全量
               softmax)。maskedTrainHead=false 就是"旧学习问题"的对照组。
            */
            if (maskedTrainHead && !s.legalIdx.empty()) {
                /* [2026-12-24 P11] 批内标准化: A 换成 (A − 批均值)/批标准差 */
                const float advUsed = ppoAdvNormalizeBatch
                                          ? (float)(((double)s.advantage - advMean) / advSd)
                                          : s.advantage;
                accumulateGradSparse(state, s.legalIdx, s.actionIdx, s.actionProb,
                                     s.valueTarget, s.oldProb,
                                     s.sampledAction, advUsed);
                continue;
            }
            /* 稀疏目标 -> 稠密: 只填非零项, 其余清零 */
            target.fill(0.0f);
            for (std::size_t k = 0; k < s.actionIdx.size(); k++) {
                const int a = s.actionIdx[k];
                if (a >= 0 && a < actionDim) {
                    target[(std::size_t)a] = s.actionProb[k];
                }
            }
            accumulateGrad(state, target, s.valueTarget);
        }
    }
    /*
       [2026-12] **延迟权重梯度**（`RL::deferDWGrad()`）：本批的每个样本都只把
       (dq,dk,dv,x,e,a) 攒进 MHA 的缓冲，这里一次性用 K=S 的 GEMM 把整批累加进 g.w*。
       收益：g.w* 的写放大从"每样本一次"降到"每批一次"（S=64 ⇒ 1/64 的访存）。
       必须在 applyGradients 之前、且必须在本函数内恢复标志（异常/早退时不留脏状态）。
       口径：累加顺序变了 ⇒ 与旧实现非逐位（同 C3，容差闸门验收）。
    */
    deferDWGrad() = false;
    flushDeferredGradAll();
    finalizeMoeBatch();
    applyGradients(lr);
    return true;
}

/* 遍历三条链，把延迟攒下的 MHA 权重梯度一次性刷进去（见 learnFromReplay 的说明） */
void RL::PPO::flushDeferredGradAll()
{
    /* `Net` 的 `operator[]` / `size()` 是公开的（`layers` 本身是 protected） */
    for (std::size_t i = 0; i < actorP.size(); i++) {
        iLayer *l = actorP[i];
        if (l != nullptr) { l->flushDeferredGrad(); }
    }
    for (std::size_t i = 0; i < critic.size(); i++) {
        iLayer *l = critic[i];
        if (l != nullptr) { l->flushDeferredGrad(); }
    }
    /*
       [2026-12 P8] 共享 trunk 口径：`SharedTrunkNet` 原本**没有** `flushDeferredGrad()`
       （它是三张 `Net` 的包装、不继承 `iLayer`），所以那时只能在 `learnFromReplay`
       里把延迟关掉。现在它有了同语义的转发 ⇒ 共享口径也能吃到延迟累积的加速。
    */
    if (sharedTrunk_) { sharedTrunk_->flushDeferredGrad(); }
}

void RL::PPO::learnSelfPlay(std::vector<Step>& trajectory,
                            float finalOutcome,
                            float learningRate,
                            bool applyNow)
{
    int end = (int)trajectory.size() - 1;
    if (end < 0) return;

    /*
       ---- 折现回报必须**逐手翻转视角** ----

       设 V(s_i) 是"第 i 步走子方"视角的价值 (状态编码是规范视角, 所以价值头输出的
       就是走子方的价值)。相邻两步的走子方互为对手, 于是:

           V(s_i) = reward_i + gamma * ( -V(s_{i+1}) )  =  reward_i - gamma * V(s_{i+1})
                     ^^^^^^^^          ^^^^^^^^^^^^^^
                     走子方视角         下一步是**对手**视角, 取负才换回自己这边

       原来的实现写的是 `r = reward + gamma * r` (加号), 等于把对手的价值当成自己的,
       相邻两手之间就错一次符号; 再叠上调用方传进来的"黑方视角终局值", 红方走的
       那些步拿到的目标整体是反的 (红方赢的棋, 对红方反而成了"在输")。这类错误不会
       报错, 只会让 critic 退化成材质计数器, 而 MCTS 的叶子估值正是靠它。

       初始值: 进来时 r 代表 V(s_{end+1}), 也就是"最后一步走完之后该走棋的那一方"
       (= m_end 的对手) 的价值; 而 finalOutcome 是从 m_end 看的, 所以取负。
    */
    const std::vector<float> returns = discountedReturns(trajectory, finalOutcome);

    /*
       ---- 整条轨迹累积一次更新 (P3 的累积在在线路径上的落地) ----

       原来是逐步 trainStep: 每步一次完整的全参数 RMSProp, 而且 lastLoss 只留**最后
       一条样本**的值 —— 界面上那条"训练损失曲线"因此画的是单样本损失 (目标的量级
       由最后一步吃了什么决定), 实测"最后一条 / 整条批平均"能差 1.5 倍以上, 遇到
       吃車/吃將那种重尾样本差几个数量级, 曲线看起来就是低占空比的脉冲。

       改成累积整条轨迹再 applyGradients 一次, 同时拿到两件事:
         * 上报的是**批平均**损失 (与 DQN 报"平均平方 TD 误差"同一口径);
         * 优化器调用次数从 N 次降到 1 次 —— 实测每样本便宜 2.9x
           (见 test_ppomcts 的 [9] 与 chinesechess/docs/agents_design.md §17.3)。
    */
    resetMoeBatchStats();
    if (advantagePolicy) {
        /*
           [2026-12] 回报加权 (REINFORCE): 见 ppo.h 的 `advantagePolicy` 说明。
           权重按轨迹内均值中心化 —— 常数基线对**期望**零贡献, 只降方差。
           权重为 0 (整条轨迹回报一致) 时退化成"不学", 这正是应有的行为:
           没有任何一步比别的步更好, 就没有策略更新的方向。
        */
        const std::size_t n = returns.size();
        double mean = 0.0;
        for (std::size_t t = 0; t < n; t++) { mean += (double)returns[t]; }
        mean = (n > 0) ? (mean / (double)n) : 0.0;
        advPolicySteps_++;
        for (std::size_t t = 0; t < n; t++) {
            const float w = (float)((double)returns[t] - mean);
            advPolicyAbsWeightSum_ += std::fabs((double)w);
            advPolicyWeightCount_++;
            accumulateGrad(trajectory[t].state, trajectory[t].action, returns[t], w);
        }
    } else {
        for (int t = 0; t <= end; t++) {
            accumulateGrad(trajectory[(std::size_t)t].state,
                           trajectory[(std::size_t)t].action,
                           returns[(std::size_t)t]);
        }
    }
    finalizeMoeBatch();
    /*
       [2026-12] `applyNow == false` ⇒ 只把梯度累积进优化器的 g 缓冲区, **不动权重**。
       这是 `onlineAccumMoves` (见 ppo.h) 的落地: 在线路径每 K 手才更新一次, 于是
       优化器步数少 K 倍, 而每步的样本多 K 倍。默认 (applyNow=true) 逐位不变。
    */
    if (applyNow) {
        applyGradients(learningRate);
        onlineAccumApplies++;
        onlineAccumPending = 0;
    } else {
        onlineAccumPending++;
    }

    exploringRate *= 0.99999f;
    if (exploringRate < 0.01f) exploringRate = 0.01f;
}

std::vector<float> RL::PPO::discountedReturns(const std::vector<Step> &trajectory,
                                              float finalOutcome) const
{
    std::vector<float> rewards(trajectory.size(), 0.0f);
    for (std::size_t i = 0; i < trajectory.size(); i++) {
        rewards[i] = trajectory[i].reward;
    }
    return discountedReturnsFromRewards(rewards, finalOutcome);
}

std::vector<float> RL::PPO::discountedReturnsFromRewards(const std::vector<float> &rewards,
                                                         float finalOutcome) const
{
    std::vector<float> returns(rewards.size(), 0.0f);
    if (rewards.empty()) {
        return returns;
    }
    /* 推导见上面 learnSelfPlay 的注释 (视角逐手翻转 + 终局取负) */
    float r = -finalOutcome;
    for (int i = (int)rewards.size() - 1; i >= 0; i--) {
        r = rewards[(std::size_t)i] - gamma * r;
        returns[(std::size_t)i] = r;
    }
    return returns;
}

/* ------------------------------------------------------------------
 *  [2026-11 M2] λ-return: 与 `discountedReturns` 同一套视角/符号约定, 只把
 *  "下一步的回报"换成 `(1−λ)·V(s_{t+1}) + λ·G_{t+1}`。
 *
 *  符号为什么是减号: `discountedReturnsFromRewards` 里是 `r = reward − γ·r`,
 *  其中被减的那个 `r` 是**对手视角**的下一步回报 —— 走子方视角 = 减去对手视角。
 *  这里 `valuesAtStep[t+1]` 是价值头在 s_{t+1} 对**该步走子方 (= 对手)** 的输出,
 *  所以同样要减。二者一致, 不是随手写的符号。
 * ------------------------------------------------------------------ */
std::vector<float> RL::PPO::lambdaReturns(const std::vector<Step> &trajectory,
                                          float finalOutcome,
                                          const std::vector<float> &valuesAtStep) const
{
    const std::size_t n = trajectory.size();
    std::vector<float> returns(n, 0.0f);
    if (n == 0) { return returns; }
    if (valuesAtStep.size() != n) {
        /* 长度不符 ⇒ 退回纯 MC (调用方应当先确认); 宁可退化也不猜 */
        return discountedReturns(trajectory, finalOutcome);
    }
    const float lam = (lambdaReturn < 0.0f) ? 0.0f : ((lambdaReturn > 1.0f) ? 1.0f : lambdaReturn);
    /* 末步: 与纯 MC 完全一致 (终局/自举值就是它的目标) */
    float g = finalOutcome;
    returns[n - 1] = g;
    for (int i = (int)n - 2; i >= 0; i--) {
        const float vNext = valuesAtStep[(std::size_t)i + 1];
        const float boot = (1.0f - lam) * vNext + lam * g;
        g = trajectory[(std::size_t)i].reward - gamma * boot;
        returns[(std::size_t)i] = g;
    }
    return returns;
}

/* ------------------------------------------------------------------
 *  [2026-12] GAE 优势 (真 PPO 那一支的 A_t) —— 与 discountedReturns / lambdaReturns
 *  **同一套符号约定**: 状态编码是走子方视角, 相邻两步的走子方互为对手, 所以"下一步"
 *  那一项要取负号 (推导见 learnSelfPlay 上方那段长注释)。
 *
 *      delta_t     = r_t − γ·V(s_{t+1}) − V(s_t)          (t < N−1)
 *      delta_{N−1} = r_{N−1} + γ·finalOutcome − V(s_{N−1})
 *      A_t         = delta_t − γ·λ·A_{t+1}                (A_N = 0)
 *
 *  为什么末步是 `+ γ·finalOutcome` 而不是 `+ γ·V(bootstrap)`:
 *  与 `discountedReturnsFromRewards` 的末步完全一致 —— 那一支初始 `r = -finalOutcome`,
 *  于是 G_{N−1} = r_{N−1} − γ·(−finalOutcome) = r_{N−1} + γ·finalOutcome。
 *  (截断局的自举值由调用方放进 `finalOutcome`, 与 valueTarget 同一口径。)
 *
 *  两条可查的极限 (都进 test_policy_objective):
 *    * λ = 0                 ⇒ A_t 就是一步 TD 误差 delta_t;
 *    * V ≡ 0 且 λ = 1        ⇒ A_t 退化成 discountedReturns (= MC 回报)。
 * ------------------------------------------------------------------ */
/* [2026-12-24 P12] β 退火: 见 ppo.h 的同名注释。未配退火 ⇒ 一个字节都不改。 */
void RL::PPO::annealAdvBeta(int episode)
{
    if (!(ppoAdvBetaStart > 0.0f) || ppoAdvBetaAnnealEpisodes <= 0) {
        return;
    }
    double k = (double)episode / (double)ppoAdvBetaAnnealEpisodes;
    if (k < 0.0) { k = 0.0; }
    if (k > 1.0) { k = 1.0; }
    const double start = (double)ppoAdvBetaStart;
    const double target = (double)ppoAdvBetaTarget;
    ppoAdvBeta = (float)(start + (target - start) * k);
    ppoAdvBetaEpisode_ = episode;
}

/*
   [2026-12-24 P12-fix] 每打一局推进一格: **先 +1 再定 β** ⇒ 第 g 局用 β(g)。
   为什么"先 +1": 退火局数 = 总局数时, **最后一局正好落在终点 β** (否则停在
   β(N−1), 存下来的权重就不是"终点那一配")。见 ppo.h 的同名注释。
*/
void RL::PPO::advanceAdvBeta()
{
    if (!(ppoAdvBetaStart > 0.0f) || ppoAdvBetaAnnealEpisodes <= 0) {
        return;
    }
    const int ep = ppoAdvBetaEpisode_ + 1;
    annealAdvBeta(ep);
}

std::vector<float> RL::PPO::gaeAdvantages(const std::vector<float> &rewards,
                                          const std::vector<float> &valuesAtStep,
                                          float finalOutcome,
                                          float gamma, float lambda,
                                          bool normalize) const
{
    const std::size_t n = rewards.size();
    std::vector<float> adv(n, 0.0f);
    if (n == 0 || valuesAtStep.size() != n) {
        return adv;                     /* 长度不符 ⇒ 全 0 (调用方会数出"无效样本") */
    }
    const float lam = (lambda < 0.0f) ? 0.0f : ((lambda > 1.0f) ? 1.0f : lambda);
    /*
       [2026-12-24 P9] 先把每步 delta 算出来 —— 整条求和 (递推) 与 VECT 截断求和
       要的是**同一批 delta**, 只有求和方式不同。这样两条分支的差只可能来自求和,
       不会掺进 delta 的计算差异。
    */
    std::vector<float> deltas(n, 0.0f);
    for (int i = (int)n - 1; i >= 0; i--) {
        const float vCur = valuesAtStep[(std::size_t)i];
        float vNext = 0.0f;
        if ((std::size_t)i + 1 < n) {
            vNext = -valuesAtStep[(std::size_t)i + 1];      /* 对手视角 ⇒ 取负 */
        } else {
            vNext = finalOutcome;                          /* 末步: 终局值 (同一视角) */
        }
        deltas[(std::size_t)i] = rewards[(std::size_t)i] + gamma * vNext - vCur;
    }
    /* L = ppoGaeHorizon; 0 (或 >= n) ⇒ 整条轨迹求和, 与原实现逐位一致 */
    const std::size_t horizon = (ppoGaeHorizon > 0) ? (std::size_t)ppoGaeHorizon : n;
    if (horizon >= n) {
        float nextAdv = 0.0f;
        for (int i = (int)n - 1; i >= 0; i--) {
            nextAdv = deltas[(std::size_t)i] - gamma * lam * nextAdv;   /* 下一步的优势是"对手视角" */
            adv[(std::size_t)i] = nextAdv;
        }
    } else {
        /*
           递推 A_t = delta_t − γλ·A_{t+1} 展开就是交替级数, 截断到 L 步:
               A_t = Σ_{l=0}^{L−1} (−1)^l (γλ)^l · delta_{t+l}
           于是 L=1 ⇒ A_t = delta_t (与 λ=0 那一支同值), L 越大越接近整条求和。
        */
        const float decay = gamma * lam;
        for (std::size_t t = 0; t < n; t++) {
            float acc = 0.0f;
            float w = 1.0f;
            float sign = 1.0f;
            for (std::size_t l = 0; l < horizon && (t + l) < n; l++) {
                acc += sign * w * deltas[t + l];
                sign = -sign;
                w *= decay;
            }
            adv[t] = acc;
        }
    }
    if (!normalize) {
        return adv;
    }
    /* 局内标准化 (mean 0 / std 1): 样本来自跨局回放池, 全池标准化会让尺度随池龄漂 */
    double mean = 0.0;
    for (std::size_t i = 0; i < n; i++) { mean += (double)adv[i]; }
    mean /= (double)n;
    double var = 0.0;
    for (std::size_t i = 0; i < n; i++) {
        const double d = (double)adv[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    const double sd = std::sqrt(var);
    if (!(sd > 1e-12)) {
        return adv;                     /* 常数优势: 不缩放 (缩成 0 就把信号抹了) */
    }
    for (std::size_t i = 0; i < n; i++) {
        adv[i] = (float)(((double)adv[i] - mean) / sd);
    }
    return adv;
}

bool RL::PPO::save(const std::string &actorPara, const std::string &criticPara)
{
    /*
       两次调用都要**无条件执行**, 所以先各自存结果再与 —— 写成
       `a.save(x) == 0 && b.save(y) == 0` 会在第一个失败时短路掉第二个,
       于是 actor 写失败时 critic 文件不会被刷新 (留下新旧不一致的一对)。
    */
    /*
       [2026-11 O17] 共享口径: `_actor` = [骨干 | 策略头], `_critic` = [价值头]。
       仍然是**两个文件** (界面的元数据表与 test_gui_seq_wiring [8] 都钉住这一点),
       但 `_critic` 里不再有骨干 —— 共享口径下它只有一份, 没有第二份可写。
       两条分支都会**无条件**跑完自己的两次写 (同一条不短路纪律)。
    */
    if (sharedTrunk_) {
        const int a = sharedTrunk_->saveActor(actorPara, weightSemanticTag);
        const int c = sharedTrunk_->saveValue(criticPara, weightSemanticTag);
        return (a == 0) && (c == 0);
    }
    /*
       [2026-12-24 M8] 语义标签 (默认空 ⇒ 字节与改动前相同) 随两个文件一起写。
       走 `saveWith(file, tag)` 而不是给成员设标签: `save` 是 const 成员函数,
       而 `Net` 的拷贝构造是 delete 的 (O9b) ⇒ 不能"拷一份再设标签"。
    */
    const int a = actorP.saveWith(actorPara, weightSemanticTag);
    const int c = critic.saveWith(criticPara, weightSemanticTag);
    return (a == 0) && (c == 0);
}

bool RL::PPO::load(const std::string &actorPara, const std::string &criticPara)
{
    /*
       [2026-11 M2c] 有界头的**已知缺口**: 权重文件只记形状 (元素个数), 不记
       "最后一层用的是 Linear 还是 Tanh" —— 两者形状完全相同 (hidden -> 1),
       所以把线性头的权重装进有界头 (或反过来) 都会**静默成功**。
       前者 = 输出被 tanh 压缩 (一份 |V|≈1.3 的线性头会立刻变成 ≈0.87),
       后者 = 本该有界的头退化回无界。两种都不会报错, 只会让读数悄悄变味。
       因此: 只要这个开关开着, 载入时就**必须**提醒 (无法自动判定, 只能说出来)。
    */
    if (boundedCriticHead) {
        std::cerr << "[weights] 注意: 已启用有界 critic 头 (Tanh); 若权重来自线性头,"
                     " 其价值输出会被 tanh 压缩 —— 权重文件不记录该口径 (见 M2c)" << std::endl;
    }
    /* 同上: 不短路, 两个都尝试 */
    /*
       [2026-11 O17] 共享口径分两次载入 (骨干+策略头 / 价值头)。`Net::load` 是
       "整文件预校验通过才改网络"的, 所以失败的那一段本身没被改坏; 但两段之间仍可能
       出现"骨干换了、价值头没换"的混合状态, 调用方必须当失败处理 (与下面同一口径)。
    */
    if (sharedTrunk_) {
        const int a = sharedTrunk_->loadActor(actorPara, weightSemanticTag);
        const int c = sharedTrunk_->loadValue(criticPara, weightSemanticTag);
        if (a != 0 || c != 0) {
            std::cerr << "[weights] PPO::load 失败 (共享 trunk): 骨干+策略头="
                      << (a == 0 ? "ok" : "拒绝") << ", 价值头="
                      << (c == 0 ? "ok" : "拒绝")
                      << " —— 权重可能处于不一致的混合状态" << std::endl;
            return false;
        }
        return true;
    }
    /*
       [2026-12-24 M8] 期望的语义标签交给两个 Net 去核对 (`Net::load` 里判:
       文件有标签且不同 ⇒ 拒绝; 文件没标签 ⇒ 照旧接受并计数)。
    */
    actorP.semanticTag = weightSemanticTag;
    critic.semanticTag = weightSemanticTag;
    const int a = actorP.load(actorPara);
    const int c = critic.load(criticPara);
    if (a != 0 || c != 0) {
        /*
           注意: 单个 Net::load 是"整文件预校验通过才改动网络"的 (见 net.hpp), 所以
           失败的那个网络本身没有被改坏; 但**两个之间**可能出现"actor 换了、critic
           没换"的混合状态。调用方必须把它当成失败处理并停止继续训练, 而不是接着用。
        */
        std::cerr << "[weights] PPO::load 失败: actor="
                  << (a == 0 ? "ok" : "拒绝") << ", critic="
                  << (c == 0 ? "ok" : "拒绝")
                  << " —— 权重可能处于 actor/critic 不一致的混合状态" << std::endl;
        return false;
    }
    return true;
}

/* ============================================================
 *  稀疏 MoE 诊断
 * ============================================================ */
namespace {

/*
   Net::operator[] 没有 const 重载 (SACAZAgent 里也是 const_cast 绕过去的),
   这几个诊断函数逻辑上只读, 所以统一在这里做一次转换。
*/
std::vector<RL::ISparseMoE*> moeLayersOf(const RL::Net &net)
{
    RL::Net &self = const_cast<RL::Net&>(net);
    return sparseMoeLayers(self);
}

/* [2026-10 第五轮] 同一套 const_cast 手法: token 级 MoE 的只读诊断 */
std::vector<RL::iLayer*> tokenMoeLayersOf(const RL::Net &net)
{
    RL::Net &self = const_cast<RL::Net&>(net);
    return tokenMoeLayers(self);
}

} // namespace

int RL::PPO::moeLayerCount() const
{
    return sharedTrunk_ ? (int)moeLayersOf(actorP).size() : (int)(moeLayersOf(actorP).size() + moeLayersOf(critic).size());
}

/*
   [2026-10] 两个"专家级旋钮"的入口 (位置编码模式 / dropout)。

   [2026-10 第五轮] 遍历范围从"只遍历 MoE 层"扩成**遍历整条链的每一层** —— 因为
   `SeqThenMlpExperts` 的 seq trunk 在 MoE **外面** (链是 seq -> adapter -> moe -> 头),
   只走 MoE 层够不到它。分层看:
     * SparseMoE 的覆写把调用转发给每个专家 (只有 SeqExperts 那一支响应);
     * 直接放在链里的 SeqTransformerExpert (SeqThenMlpExperts 的 trunk / ConvThenSeq
       的第二层) 自己也实现了 setPosModeByKey / setExpertDropout;
     * 其余层 (MlpExpert / 头 / adapter / conv) 默认返回 false。
   于是返回 false 的含义仍然是"这个骨干没有任何一层支持它", 与改动前一致;
   而 ConvThenSeq / SeqThenMlpExperts 从"够不到"变成"够得到"——这正是扩展遍历的目的。
   默认路径 (只建 MoE 的骨干) 的行为一个字节都不变。
*/
bool RL::PPO::setExpertPosMode(const std::string &key)
{
    bool ok = false;
    for (int pass = 0; pass < 2; pass++) {
        RL::Net &net = (pass == 0) ? actorP : critic;
        for (std::size_t i = 0; i < net.size(); i++) {
            ok = net[i]->setPosModeByKey(key) || ok;
        }
    }
    return ok;
}

bool RL::PPO::setExpertDropout(float p)
{
    bool ok = false;
    for (int pass = 0; pass < 2; pass++) {
        RL::Net &net = (pass == 0) ? actorP : critic;
        for (std::size_t i = 0; i < net.size(); i++) {
            ok = net[i]->setExpertDropout(p) || ok;
        }
    }
    return ok;
}

int RL::PPO::moeExpertCount() const
{
    std::vector<ISparseMoE*> layers = moeLayersOf(actorP);
    return layers.empty() ? 0 : layers[0]->expertCount();
}

int RL::PPO::moeTopK() const
{
    std::vector<ISparseMoE*> layers = moeLayersOf(actorP);
    return layers.empty() ? 0 : layers[0]->topK();
}

/*
 * [2026-10] 实时路由探针 —— **取 actor (策略网) 的**, 不是 critic 的。
 * 理由: 界面要回答的是"现在这个决策走了哪个专家", 那是策略网的事; critic 每次估值
 * 也前向, 但它算的是价值。`moeUsage` 把两个网**相加**是"容量/流量"口径, 与这里的
 * "谁在做决策"不是同一个问题 —— 混在一起会显示成一个既不是 actor 也不是 critic 的
 * 东西 (两个层的序号还被覆盖)。
 */
const RL::MoERouteProbe *RL::PPO::moeRouteProbe() const
{
    std::vector<ISparseMoE*> layers = moeLayersOf(actorP);
    return layers.empty() ? nullptr : layers[0]->routeProbe();
}

/*
 * [2026-10 第五轮] token 级 MoE 的探针 (呼吸灯)。骨架上只有一层 seq trunk, 层内由
 * `SeqTransformerExpert::tokenMoeRouteProbe()` 自己挑"最后一个开着 token MoE 的 block"。
 * 与上面同一个口径: **只读 actor (策略网)** —— 灯要回答"这一步在怎么分工", 而 critic
 * 每次都前向估值, 混进来就不是同一个问题了。
 *
 * ⚠ 这个函数存在的理由就是"用户看到这个模型的 MoE 负载没有呼吸显示": 之前只接了
 * `moeRouteProbe()`, 而 tok-moe 骨干没有棋盘级 `SparseMoE` 层 ⇒ 那一支永远返回 nullptr,
 * 界面于是**一帧都不画**。接线是三处: 这里 → `PPOMCTSAgent::moeRouteProbe()` →
 * `ChessBoard::moeDiagnostics(AGENT_PPOMCTS_TOKMOE)` 里 `m_liveMoeProbe.store(...)`。
 */
const RL::MoERouteProbe *RL::PPO::tokenMoeRouteProbe() const
{
    std::vector<iLayer*> layers = tokenMoeLayersOf(actorP);
    if (layers.empty()) { return nullptr; }
    return layers[0]->tokenMoeRouteProbe();
}

/*
 * [2026-10] TB 专家的结构自检读数 —— 走 `iLayer` 的通用读数接口
 * (attnHeadsRequested / attnHeadsUsed / attnHeadDim / attnElements), 所以这里
 * **不需要**知道 MoE 里装的是哪一种专家: 非 TransformerBlock 骨干返回 -1 / 0,
 * 上层照原样打印即可。骨架用 actor 的第 0 层 (MoE 层)。
 *
 * [2026-10 第五轮 · 下一步实验] **没有 MoE 的骨干也要能报**: `SeqPlain`(单 trunk +
 * 共享 FFN) 与 `SeqThenMlpExperts`(trunk 在 MoE **外面**) 的第一层本身就是"带注意力的
 * 那一层", 以前这里只看 `moeLayers[0]->firstExpertLayer()` ⇒ 两者都读到 -1, 面板于是
 * 干脆不打印头数。现在补一条兜底: **没有 MoE 时取链里第一个"自报有注意力"的层**。
 * 这不会改变任何既有骨干的读数 (有 MoE 时仍走原来的路)。
 */
static RL::iLayer *backboneAttnLayerOf(const RL::Net &net)
{
    std::vector<RL::ISparseMoE*> moes = moeLayersOf(net);
    if (!moes.empty()) {
        RL::iLayer *ex = moes[0]->firstExpertLayer();
        if (ex != nullptr) { return ex; }
    }
    RL::Net &self = const_cast<RL::Net&>(net);
    for (std::size_t i = 0; i < self.size(); i++) {
        RL::iLayer *l = self[i];
        if (l != nullptr && l->attnHeadsRequested() > 0) { return l; }
    }
    return nullptr;
}

int RL::PPO::tbHeadsRequested() const
{
    iLayer *ex = backboneAttnLayerOf(actorP);
    return (ex == nullptr) ? -1 : ex->attnHeadsRequested();
}
int RL::PPO::tbHeadsUsed() const
{
    iLayer *ex = backboneAttnLayerOf(actorP);
    return (ex == nullptr) ? -1 : ex->attnHeadsUsed();
}
int RL::PPO::tbHeadDim() const
{
    iLayer *ex = backboneAttnLayerOf(actorP);
    return (ex == nullptr) ? -1 : ex->attnHeadDim();
}
long long RL::PPO::tbAttnElements() const
{
    iLayer *ex = backboneAttnLayerOf(actorP);
    if (ex == nullptr) { return 0; }
    const long long n = ex->attnElements();
    return (n > 0) ? n : 0;
}

/*
 * 一个 TB 专家的参数拆解。**故意只用 iLayer 的通用读数**: 容器层 (TransformerBlock)
 * 把它自己的三块 (注意力 / FFN / LN) 报出来, 免得这里 dynamic_cast 到模板。
      注意力 = 4·d_model²   (3 份 qkv + 1 份 wo, 与头数无关 —— 头数只影响 d_k 的切分)
      FFN    = 2·d_model·d_ff + d_ff + d_model
      LN     = 4·d_model
 * 非 TB 专家返回全 0 (调用方据此判断"这一档没有注意力支路")。
 */
void RL::PPO::tbExpertParamBreakdown(long long &attn, long long &ffn, long long &ln) const
{
    attn = 0; ffn = 0; ln = 0;
    /* [2026-10 第五轮 · 下一步实验] 与 tbHeads* 同一条兜底 (无 MoE 的骨干取链里第一层) */
    iLayer *ex = backboneAttnLayerOf(actorP);
    if (ex == nullptr || ex->attnElements() <= 0) { return; }
    ex->paramBreakdown(attn, ffn, ln);
}

void RL::PPO::moeUsage(std::vector<long long> &out) const
{
    out.clear();
    const int experts = moeExpertCount();
    if (experts <= 0) {
        return;
    }
    out.assign((std::size_t)experts, 0);

    std::vector<ISparseMoE*> layers = moeLayersOf(actorP);
    std::vector<ISparseMoE*> criticLayers = sharedTrunk_ ? std::vector<ISparseMoE*>() : moeLayersOf(critic);
    layers.insert(layers.end(), criticLayers.begin(), criticLayers.end());

    std::vector<long long> one;
    for (std::size_t i = 0; i < layers.size(); i++) {
        layers[i]->usageSnapshot(one);
        for (std::size_t e = 0; e < one.size() && e < out.size(); e++) {
            out[e] += one[e];
        }
    }
}

void RL::PPO::moeUsageSplit(std::vector<long long> &trainOut,
                            std::vector<long long> &inferOut) const
{
    trainOut.clear();
    inferOut.clear();
    const int experts = moeExpertCount();
    if (experts <= 0) {
        return;
    }
    trainOut.assign((std::size_t)experts, 0);
    inferOut.assign((std::size_t)experts, 0);

    std::vector<ISparseMoE*> layers = moeLayersOf(actorP);
    std::vector<ISparseMoE*> criticLayers = sharedTrunk_ ? std::vector<ISparseMoE*>() : moeLayersOf(critic);
    layers.insert(layers.end(), criticLayers.begin(), criticLayers.end());

    /* 与 moeUsage 同一口径: actor + critic 逐专家相加 (一个"容量/流量"读数) */
    std::vector<long long> t, inf;
    for (std::size_t i = 0; i < layers.size(); i++) {
        layers[i]->usageSnapshotSplit(t, inf);
        for (std::size_t e = 0; e < t.size() && e < trainOut.size(); e++) {
            trainOut[e] += t[e];
        }
        for (std::size_t e = 0; e < inf.size() && e < inferOut.size(); e++) {
            inferOut[e] += inf[e];
        }
    }
}

void RL::PPO::moeBiasSnapshot(std::vector<float> &out) const
{
    out.clear();
    std::vector<ISparseMoE*> layers = moeLayersOf(actorP);
    if (layers.empty()) {
        return;
    }
    layers[0]->lossFreeBiasSnapshot(out);
}

void RL::PPO::resetMoeUsage()
{
    std::vector<ISparseMoE*> layers = moeLayersOf(actorP);
    std::vector<ISparseMoE*> criticLayers = sharedTrunk_ ? std::vector<ISparseMoE*>() : moeLayersOf(critic);
    layers.insert(layers.end(), criticLayers.begin(), criticLayers.end());
    for (std::size_t i = 0; i < layers.size(); i++) {
        layers[i]->resetUsage();
    }
}

bool RL::PPO::hasTokenMoe() const
{
    return !tokenMoeLayersOf(actorP).empty() || !tokenMoeLayersOf(critic).empty();
}

void RL::PPO::setTokenMoeLossFreeBias(bool on, float rate)
{
    tokenMoeLossFreeBias = on;
    tokenMoeLossFreeBiasRate = (rate > 0.0f) ? rate : 0.0f;
    std::vector<iLayer*> layers = tokenMoeLayers(actorP);
    for (std::size_t i = 0; i < layers.size(); i++) {
        layers[i]->tokenMoeSetLossFreeBias(tokenMoeLossFreeBias, tokenMoeLossFreeBiasRate);
    }
    std::vector<iLayer*> criticLayers = sharedTrunk_ ? std::vector<iLayer*>() : tokenMoeLayers(critic);
    for (std::size_t i = 0; i < criticLayers.size(); i++) {
        criticLayers[i]->tokenMoeSetLossFreeBias(tokenMoeLossFreeBias,
                                                 tokenMoeLossFreeBiasRate);
    }
}

void RL::PPO::tokenMoeUsage(std::vector<long long> &out) const
{
    out.clear();
    std::vector<iLayer*> layers = tokenMoeLayersOf(actorP);
    std::vector<iLayer*> criticLayers = sharedTrunk_ ? std::vector<iLayer*>() : tokenMoeLayersOf(critic);
    layers.insert(layers.end(), criticLayers.begin(), criticLayers.end());
    for (std::size_t i = 0; i < layers.size(); i++) {
        std::vector<long long> u;
        layers[i]->tokenMoeUsage(u);
        if (out.size() < u.size()) { out.resize(u.size(), 0); }
        for (std::size_t k = 0; k < u.size(); k++) { out[k] += u[k]; }
    }
}

/*
   [2026-10 第五轮 · 诊断] 每格 × 每专家 的累计选中计数 (长度 T*E)。
   ⚠ 只取 **actor** (策略网): "专家学到的分工"问的是策略怎么分流, 而 critic 的 FFN
   是另一套参数、路由也不同; 把两边相加会得到一张"两个分布的平均", 反而看不清。
   (上面 tokenMoeUsage 相加两边是历史口径: 那张图只用于"有没有塌到少数专家"。)
*/
void RL::PPO::tokenMoeCellUsage(std::vector<long long> &out) const
{
    out.clear();
    std::vector<iLayer*> layers = tokenMoeLayersOf(actorP);
    for (std::size_t i = 0; i < layers.size(); i++) {
        std::vector<long long> u;
        layers[i]->tokenMoeCellUsage(u);
        if (out.size() < u.size()) { out.resize(u.size(), 0); }
        for (std::size_t k = 0; k < u.size(); k++) { out[k] += u[k]; }
    }
}
