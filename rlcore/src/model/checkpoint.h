/*
 * ============================================================================
 *  rlcore/model/checkpoint.h - 统一检查点（v2 写出 / v1+v2 读入）
 * ============================================================================
 *
 *  此前有**两套**存盘格式：`nn/nn_net.cpp` 的 ICNN（magic + 10 个配置字段 + 裸 float）
 *  与 `chinesechess/src/rl/weightio.hpp` 的另一套；两者都**没有元数据**（训练到第几步、
 *  什么配置、当时的读数），于是"这个 .dat 是哪来的"只能靠文件名猜。本模块统一成一种：
 *
 *  v2 布局（全部小端）:
 *      magic "RLCK"   4 字节
 *      version u32    = 2
 *      metaLen u32    | meta 文本（每行 `key=value`，UTF-8）
 *      count   u32    | 每个张量:
 *                         nameLen u32, name
 *                         rank    u8, dims[rank] i32
 *                         dtype   u8 (0=F32)
 *                         numel   i64
 *                         crc32   u32（对原始 float 字节）
 *                         data    numel*4 字节
 *
 *  三条约束（都是"以前吃过亏"的地方）:
 *    1. **带 CRC32**：截断/损坏的文件必须**响亮失败**并说明原因，绝不静默载入半个模型。
 *    2. **带元数据**：`step/seed/config/metrics` 都进同一个文件；`key` 允许带 `/`
 *       （例如 `metric.training/ev`），便于直接喂给 TensorBoard 风格的读出。
 *    3. **v1 仍然可读**：旧 `nn::INet::save` 的 ICNN 文件由 `loadLegacyICNN` 解析，
 *       `nn::INet::load` 先试 v2、失败再试 v1 —— 老检查点不需要转换就能用。
 *
 *  ⚠ 不做：跨精度（F16/Q8）的落盘。`DType::F16` 在类型系统里存在但没有转换路径，
 *  本模块只写 F32；要用别的精度先补 `data/` 的转换（台账 P3 里记着）。
 * ============================================================================
 */
#ifndef RLCORE_MODEL_CHECKPOINT_H
#define RLCORE_MODEL_CHECKPOINT_H

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "data/tensor.h"
#include "data/tensor_codec.h"

namespace RL {
namespace model {

/* 元数据：有序 key=value（有序是为了"存进去什么样、读出来什么样"） */
class CheckpointMeta
{
public:
    void set(const std::string &key, const std::string &value)
    {
        for (auto &kv : m_items) {
            if (kv.first == key) {
                kv.second = value;
                return;
            }
        }
        m_items.emplace_back(key, value);
    }
    bool has(const std::string &key) const
    {
        for (const auto &kv : m_items) {
            if (kv.first == key) { return true; }
        }
        return false;
    }
    /* 取不到返回空串（调用方自己判 has()）；不用抛异常是因为"缺元数据"是常态 */
    std::string get(const std::string &key) const
    {
        for (const auto &kv : m_items) {
            if (kv.first == key) { return kv.second; }
        }
        return std::string();
    }
    const std::vector<std::pair<std::string, std::string>> &items() const { return m_items; }
    std::size_t size() const { return m_items.size(); }

private:
    std::vector<std::pair<std::string, std::string>> m_items;
};

/* 一个命名张量（值语义：存/读都是独立副本） */
struct NamedTensor
{
    std::string name;
    std::vector<float> values; /* 行主序；形状由调用方按 name 自己解释 */
};

static constexpr std::uint32_t kCheckpointVersion = 2;
static constexpr char kCheckpointMagic[4] = { 'R', 'L', 'C', 'K' };

namespace detail {

inline void putU32(std:: ostream &o, std::uint32_t v) { o.write((const char *)&v, 4); }
inline void putI32(std::ostream &o, std::int32_t v) { o.write((const char *)&v, 4); }
inline void putI64(std::ostream &o, std::int64_t v) { o.write((const char *)&v, 8); }
inline void putU8(std::ostream &o, std::uint8_t v) { o.write((const char *)&v, 1); }

inline bool getU32(std::istream &i, std::uint32_t &v) { return (bool)i.read((char *)&v, 4); }
inline bool getI32(std::istream &i, std::int32_t &v) { return (bool)i.read((char *)&v, 4); }
inline bool getI64(std::istream &i, std::int64_t &v) { return (bool)i.read((char *)&v, 8); }
inline bool getU8(std::istream &i, std::uint8_t &v) { return (bool)i.read((char *)&v, 1); }

inline void setError(std::string *err, const std::string &msg)
{
    if (err != nullptr) { *err = msg; }
}

}  // namespace detail

/*
 *  写 v2。`tensors` 里每个张量单独一条（名字用于回读与自诊断）。
 *  失败返回 false 并写 err（不抛异常 —— 存盘失败通常是 IO 问题，调用方要能继续跑）。
 */
inline bool save(const std::string &path, const CheckpointMeta &meta,
                 const std::vector<NamedTensor> &tensors, std::string *err = nullptr)
{
    if (err != nullptr) { err->clear(); }
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        detail::setError(err, "checkpoint::save 打不开文件: " + path);
        return false;
    }
    f.write(kCheckpointMagic, 4);
    detail::putU32(f, kCheckpointVersion);

    /* 元数据文本 */
    std::string metaText;
    for (const auto &kv : meta.items()) {
        metaText += kv.first;
        metaText += '=';
        metaText += kv.second;
        metaText += '\n';
    }
    detail::putU32(f, (std::uint32_t)metaText.size());
    f.write(metaText.data(), (std::streamsize)metaText.size());

    /* 张量表 */
    detail::putU32(f, (std::uint32_t)tensors.size());
    for (const NamedTensor &t : tensors) {
        detail::putU32(f, (std::uint32_t)t.name.size());
        f.write(t.name.data(), (std::streamsize)t.name.size());
        detail::putU8(f, 1);                     /* rank（本模块只存一维扁平数据） */
        detail::putI32(f, (std::int32_t)t.values.size());
        detail::putU8(f, 0);                     /* dtype = F32 */
        detail::putI64(f, (std::int64_t)t.values.size());
        const std::uint32_t crc = codec::crc32((const std::uint8_t *)t.values.data(),
                                               t.values.size() * sizeof(float));
        detail::putU32(f, crc);
        f.write((const char *)t.values.data(), (std::streamsize)(t.values.size() * sizeof(float)));
    }
    if (!f.good()) {
        detail::setError(err, "checkpoint::save 写盘失败: " + path);
        return false;
    }
    return true;
}

/*
 *  读 v2。只接受 magic "RLCK" 且 version == 2；否则返回 false（由调用方决定要不要
 *  退回 v1 —— `nn::INet::load` 就是这么做的）。
 */
inline bool load(const std::string &path, CheckpointMeta &meta,
                 std::vector<NamedTensor> &tensors, std::string *err = nullptr)
{
    if (err != nullptr) { err->clear(); }
    meta = CheckpointMeta();
    tensors.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        detail::setError(err, "checkpoint::load 打不开文件: " + path);
        return false;
    }
    char magic[4] = { 0, 0, 0, 0 };
    if (!f.read(magic, 4)) {
        detail::setError(err, "checkpoint::load 文件太短");
        return false;
    }
    if (std::memcmp(magic, kCheckpointMagic, 4) != 0) {
        detail::setError(err, "checkpoint::load 不是 v2 格式（magic 不符）");
        return false;
    }
    std::uint32_t version = 0;
    if (!detail::getU32(f, version) || version != kCheckpointVersion) {
        detail::setError(err, "checkpoint::load 版本不支持（只认 v2）");
        return false;
    }
    std::uint32_t metaLen = 0;
    if (!detail::getU32(f, metaLen) || metaLen > (1u << 20)) {
        detail::setError(err, "checkpoint::load 元数据长度异常");
        return false;
    }
    std::string metaText(metaLen, '\0');
    if (metaLen > 0 && !f.read(&metaText[0], (std::streamsize)metaLen)) {
        detail::setError(err, "checkpoint::load 元数据被截断");
        return false;
    }
    {   /* 逐行解析 key=value */
        std::size_t pos = 0;
        while (pos < metaText.size()) {
            const std::size_t eol = metaText.find('\n', pos);
            const std::string line =
                metaText.substr(pos, (eol == std::string::npos) ? std::string::npos : eol - pos);
            const std::size_t eq = line.find('=');
            if (eq != std::string::npos) { meta.set(line.substr(0, eq), line.substr(eq + 1)); }
            if (eol == std::string::npos) { break; }
            pos = eol + 1;
        }
    }
    std::uint32_t count = 0;
    if (!detail::getU32(f, count) || count > (1u << 20)) {
        detail::setError(err, "checkpoint::load 张量个数异常");
        return false;
    }
    tensors.reserve(count);
    for (std::uint32_t k = 0; k < count; ++k) {
        NamedTensor nt;
        std::uint32_t nameLen = 0;
        if (!detail::getU32(f, nameLen) || nameLen > (1u << 16)) {
            detail::setError(err, "checkpoint::load 张量名长度异常");
            return false;
        }
        nt.name.resize(nameLen);
        if (nameLen > 0 && !f.read(&nt.name[0], (std::streamsize)nameLen)) {
            detail::setError(err, "checkpoint::load 张量名被截断");
            return false;
        }
        std::uint8_t rank = 0, dtype = 0;
        std::int32_t dim0 = 0;
        std::int64_t numel = 0;
        std::uint32_t crc = 0;
        if (!detail::getU8(f, rank) || !detail::getI32(f, dim0) || !detail::getU8(f, dtype) ||
            !detail::getI64(f, numel) || !detail::getU32(f, crc)) {
            detail::setError(err, "checkpoint::load 张量头被截断");
            return false;
        }
        if (dtype != 0) {
            detail::setError(err, "checkpoint::load 只支持 F32 张量（dtype=" +
                                      std::to_string((int)dtype) + "）");
            return false;
        }
        if (numel < 0 || numel > (int64_t)(1 << 28)) {
            detail::setError(err, "checkpoint::load 元素数异常: " + std::to_string(numel));
            return false;
        }
        nt.values.resize((std::size_t)numel);
        const std::streamsize bytes = (std::streamsize)(numel * (int64_t)sizeof(float));
        if (bytes > 0 && !f.read((char *)nt.values.data(), bytes)) {
            detail::setError(err, "checkpoint::load 张量数据被截断（" + nt.name + "）");
            return false;
        }
        const std::uint32_t got = codec::crc32((const std::uint8_t *)nt.values.data(),
                                               nt.values.size() * sizeof(float));
        if (got != crc) {
            detail::setError(err, "checkpoint::load CRC 不符（" + nt.name +
                                      "）—— 文件损坏或被截断");
            return false;
        }
        tensors.push_back(std::move(nt));
    }
    return true;
}

/* ============================================================================
 *  v1（旧 `nn::INet::save` 的 ICNN）只读解析
 * ============================================================================
 * 布局: magic "ICNN" | version u32=1 | backbone i32 | fields[10] i32 |
 *       usePromo u8 | n u64 | n*float
 */
struct LegacyICNN
{
    int backbone = -1;
    std::int32_t fields[10] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    std::uint8_t usePromoHead = 0;
    std::vector<float> params;
};

inline bool loadLegacyICNN(const std::string &path, LegacyICNN &out, std::string *err = nullptr)
{
    if (err != nullptr) { err->clear(); }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        detail::setError(err, "checkpoint::loadLegacyICNN 打不开文件: " + path);
        return false;
    }
    char magic[4] = { 0, 0, 0, 0 };
    if (!f.read(magic, 4) || std::memcmp(magic, "ICNN", 4) != 0) {
        detail::setError(err, "checkpoint::loadLegacyICNN 不是 ICNN 格式");
        return false;
    }
    std::uint32_t ver = 0;
    std::int32_t backbone = -1;
    if (!detail::getU32(f, ver) || ver != 1 || !detail::getI32(f, backbone)) {
        detail::setError(err, "checkpoint::loadLegacyICNN 版本/骨干字段异常");
        return false;
    }
    std::int32_t fields[10] = { 0 };
    if (!f.read((char *)fields, sizeof(fields))) {
        detail::setError(err, "checkpoint::loadLegacyICNN 配置字段被截断");
        return false;
    }
    std::uint8_t usePromo = 0;
    if (!detail::getU8(f, usePromo)) {
        detail::setError(err, "checkpoint::loadLegacyICNN 缺少 usePromo 字节");
        return false;
    }
    std::uint64_t n = 0;
    if (!f.read((char *)&n, 8) || n > (std::uint64_t)(1 << 28)) {
        detail::setError(err, "checkpoint::loadLegacyICNN 参数个数异常");
        return false;
    }
    out.params.resize((std::size_t)n);
    if (n > 0 && !f.read((char *)out.params.data(), (std::streamsize)(n * sizeof(float)))) {
        detail::setError(err, "checkpoint::loadLegacyICNN 参数数据被截断");
        return false;
    }
    out.backbone = (int)backbone;
    for (int i = 0; i < 10; ++i) { out.fields[i] = fields[i]; }
    out.usePromoHead = usePromo;
    return true;
}

}  // namespace model
}  // namespace RL

#endif  // RLCORE_MODEL_CHECKPOINT_H
