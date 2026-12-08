/*
 * ============================================================================
 *  rlcore/data/tensor_io.h - Tensor 的文本序列化与文件 I/O (权重 save/load 往返)
 * ============================================================================
 *
 *  格式与 chinesechess 的存量权重文件**兼容** (v1 的 Net::save/load 用的是同一套):
 *
 *    v2 (默认, 无损):   <shape 逗号分隔>|b64:<crc32 8 位十六进制>:<base64 原始字节>
 *    v1 (老文件, 有损): <shape 逗号分隔>|<十进制 float, 逗号分隔>
 *
 *  为什么默认 v2 (这两条都是实测过的坑, 见 chinesechess 的历史):
 *    1. v1 十进制默认 6 位有效数字 ⇒ 存一次读回来漂移 ~1e-6 相对; 而后台训练每轮都在
 *       save→load, 等于每轮往网络里注入一次不该有的扰动;
 *    2. v1 一个 float 要 9~13 字节文本 + 解析; base64 是 5.33 字节/float 且只做位运算。
 *    v2 里带 CRC32: 截断/损坏的文件必须**响亮失败**, 不能静默载入半个模型。
 *
 *  `decodeTensorLine` **同时接受两种格式** (与 v1 的 fromString 同口径), 所以存量权重
 *  照样能读; 读失败会置 `codec::decodeFailedRef()`, 由上层汇总成"载入失败"。
 *
 *  约束: 只支持 F32 (RL::Tensor 没有别的元素类型; F16/Q8 是内核的存储格式, 不是 dtype);
 *  rank 0 的标量按 rank 1 存放 (形状写 "1", 值不变) —— 与 parseShape 的容错一致。
 */
#ifndef RLCORE_DATA_TENSOR_IO_H
#define RLCORE_DATA_TENSOR_IO_H

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>

#include "data/tensor.h"
#include "data/tensor_codec.h"

namespace RL {
namespace codec {

namespace detail {

inline Shape shapeFromString(const char *s, std::size_t n)
{
    std::vector<int> dims;
    std::size_t i = 0;
    while (i < n) {
        long long v = 0;
        bool any = false;
        while (i < n && s[i] != ',') {
            const char c = s[i];
            if (c < '0' || c > '9') {
                throw std::invalid_argument("RL::codec: 形状串含非数字字符");
            }
            v = v * 10 + (c - '0');
            any = true;
            ++i;
        }
        if (!any || v <= 0 || v > 0x7fffffff) {
            throw std::invalid_argument("RL::codec: 形状维必须为正");
        }
        dims.push_back((int)v);
        if (i < n && s[i] == ',') { ++i; }
    }
    return Shape(dims);
}

/* v1 的十进制 payload: 逗号分隔的 float; 个数必须与形状乘积一致 */
inline bool decodeDecimal(const LineView &li, Tensor &out)
{
    if (li.valueCount != (std::size_t)li.shapeProduct) {
        return false;
    }
    Tensor t = Tensor(shapeFromString(li.payload - li.shapeLen - 1, li.shapeLen));
    float *dst = t.data();
    const char *p = li.payload;
    const char *end = li.payload + li.payloadLen;
    std::size_t k = 0;
    while (p < end) {
        char *next = nullptr;
        const double v = std::strtod(p, &next);
        if (next == p) { return false; }
        if (k >= (std::size_t)t.numel()) { return false; }
        dst[k++] = (float)v;
        p = next;
        if (p < end && *p == ',') { ++p; }
    }
    if (k != (std::size_t)t.numel()) { return false; }
    out = std::move(t);
    return true;
}

}  // namespace detail

/* 编码成 v2 一行 (无换行)。非连续张量会先拷成连续 (copy 是本函数的 1 次, 不隐藏) */
inline std::string encodeTensorLine(const Tensor &t)
{
    if (!t.valid()) {
        throw std::invalid_argument("RL::codec::encodeTensorLine: 空张量");
    }
    if (t.device() != Device::CPU) {
        throw std::runtime_error("RL::codec::encodeTensorLine: 设备张量先 to(Device::CPU)");
    }
    const Tensor &src = t.isContiguous() ? t : t.contiguous();
    std::string out;
    if (t.rank() == 0) {
        out += "1|";                                  /* 标量按 rank1 存放 */
    } else {
        for (int i = 0; i < t.rank(); ++i) {
            out += std::to_string(t.shape()[i]);
            out += (i + 1 == t.rank()) ? '|' : ',';
        }
    }
    out += "b64:";
    const unsigned char *raw = reinterpret_cast<const unsigned char *>(src.data());
    const std::size_t bytes = (std::size_t)src.numel() * 4;
    char crcHex[16];
    std::snprintf(crcHex, sizeof(crcHex), "%08x", (unsigned)codec::crc32(raw, bytes));
    out += crcHex;
    out += ':';
    out += codec::base64Encode(src.data(), bytes);
    return out;
}

/* 一行 -> 张量。v2 / v1 都接受; 失败置 decodeFailed 并返回 false (out 保持不变) */
inline bool decodeTensorLine(const char *s, std::size_t n, Tensor &out)
{
    decodeFailedRef() = false;      /* 每次调用独立判定 (v1 的旗标语义) */
    LineView li;
    if (!parseLine(s, n, li)) {
        decodeFailedRef() = true;
        return false;
    }
    try {
        if (li.shapeProduct < 0) {
            decodeFailedRef() = true;
            return false;
        }
        if (!li.v2) {
            if (!detail::decodeDecimal(li, out)) {
                decodeFailedRef() = true;
                return false;
            }
            return true;
        }
        /* v2: 先校验 CRC, 再解码 (长度不对/非法字符/被截断都要失败) */
        const std::size_t bytes = (std::size_t)li.shapeProduct * 4;
        std::string buf;
        buf.resize(bytes);
        if (bytes > 0 &&
            !base64DecodeInto(v2Payload(li), v2PayloadLen(li),
                              reinterpret_cast<unsigned char *>(buf.data()), bytes, li.crcWant)) {
            decodeFailedRef() = true;
            return false;
        }
        if (codec::crc32(reinterpret_cast<const unsigned char *>(buf.data()), bytes) !=
            li.crcWant) {
            decodeFailedRef() = true;
            return false;
        }
        Tensor t = Tensor(detail::shapeFromString(s, li.shapeLen));
        if ((std::size_t)t.numel() != (std::size_t)li.shapeProduct) {
            decodeFailedRef() = true;
            return false;
        }
        if (bytes > 0) { std::memcpy(t.data(), buf.data(), bytes); }
        out = std::move(t);
        return true;
    } catch (const std::exception &) {
        decodeFailedRef() = true;
        return false;
    }
}

/* 原子写: 先写 <path>.tmp, 成功后 rename 覆盖 (失败时目标文件保持原样) */
inline bool saveTensor(const Tensor &t, const std::string &path)
{
    std::string text;
    try {
        text = encodeTensorLine(t);
    } catch (const std::exception &) {
        return false;
    }
    const std::string tmp = path + ".tmp";
    std::FILE *f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) { return false; }
    const bool wrote = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    std::fclose(f);
    if (!wrote) {
        std::remove(tmp.c_str());
        return false;
    }
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

/* 读单张量文件 (读整份文件的第一行) */
inline bool loadTensor(const std::string &path, Tensor &out)
{
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { return false; }
    std::string text;
    char buf[65536];
    std::size_t got = 0;
    while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) { text.append(buf, got); }
    std::fclose(f);
    std::size_t end = text.find('\n');
    if (end == std::string::npos) { end = text.size(); }
    return decodeTensorLine(text.data(), end, out);
}

/* 多张量 (每个一行, 顺序即结构描述) —— 与 v1 的 Net::save/load 同形态 */
inline bool saveTensorLines(const std::vector<const Tensor *> &ts, const std::string &path)
{
    std::string text;
    try {
        for (const Tensor *t : ts) {
            text += encodeTensorLine(*t);
            text += '\n';
        }
    } catch (const std::exception &) {
        return false;
    }
    const std::string tmp = path + ".tmp";
    std::FILE *f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) { return false; }
    const bool wrote = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    std::fclose(f);
    if (!wrote) {
        std::remove(tmp.c_str());
        return false;
    }
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

/* 读多张量; 任何一行失败即整体失败 (绝不静默载入半个模型) */
inline bool loadTensorLines(const std::string &path, std::vector<Tensor> &outs)
{
    std::FILE *f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { return false; }
    std::string text;
    char buf[65536];
    std::size_t got = 0;
    while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) { text.append(buf, got); }
    std::fclose(f);
    std::vector<Tensor> result;
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) { nl = text.size(); }
        std::size_t end = nl;
        while (end > pos && (text[end - 1] == '\r' || text[end - 1] == ' ')) { --end; }
        if (end > pos) {
            Tensor t;
            if (!decodeTensorLine(text.data() + pos, end - pos, t)) { return false; }
            result.push_back(std::move(t));
        }
        pos = nl + 1;
    }
    outs = std::move(result);
    return true;
}

}  // namespace codec
}  // namespace RL

#endif  // RLCORE_DATA_TENSOR_IO_H
