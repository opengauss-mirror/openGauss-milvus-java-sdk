# Milvus 对象转换规则

本指南说明官方 `io.milvus:milvus-sdk-java:3.0.12` 中的字段定义、标量空值与默认值、结构化类型、动态字段以及五类向量在 openGauss 中的映射与转换规范。

## 标量类型、可空与默认值

### 定义示例

完整可运行代码见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java)：

```java
schema.addField(AddFieldReq.builder().fieldName("optional")
        .dataType(DataType.Int64).isNullable(true).build());
schema.addField(AddFieldReq.builder().fieldName("active")
        .dataType(DataType.Bool).defaultValue(false).build());
schema.addField(AddFieldReq.builder().fieldName("counter")
        .dataType(DataType.Int64).defaultValue(0L).build());
```

### 写入与空值/默认值处理规则

| 输入情形 | 写入与读取行为 |
| --- | --- |
| 省略字段或传入 `JsonNull`，且定义了非 `null` 默认值 | 写入 Schema 定义的默认值（即使同时设置了 `nullable=true` 也优先采用默认值） |
| 省略字段或传入 `JsonNull`，无默认值且 `nullable=true` | 写入数据库 `NULL`，读取投影时返回 Java `null`（保留字段键） |
| 省略字段或传入 `JsonNull`，无默认值且 `nullable=false` | 报错 `INVALID_PARAMS`，整批拒绝写入 |
| 显式提供有效字段值 | 按传入值写入，不被默认值覆盖 |
| 未开启 `enableDynamicField` 时传入未声明字段 | 整批拒绝 |

- **默认值范围与精度**：`false`、`0` 和空字符串均为合法有效默认值。`Int64` 默认值与行值全程按长整型精度处理（支持超出 `2^53` 的精确长整型）。`defaultValue` 定义须匹配对应 Java 类型（如 `Short`/`Integer`/`Long`/`Float`/`Double`/`Boolean`/`String`），不支持直接传入字符串形式的数字作为默认值；而行写入阶段则保留官方针对数字字符串及范围内小数向整数转换的规则。
- **主键与向量**：主键字段及所有向量字段均不可设为 `nullable=true`，也不允许设置 `defaultValue`。

### 标量返回类型映射

| Milvus `DataType` | 读取返回的 Java 类型 |
| --- | --- |
| `Int8` / `Int16` / `Int32` | `Integer` |
| `Int64` | `Long` |
| `Float` / `Double` | `Float` / `Double`（写入拒绝 `NaN`/`Infinity`） |
| `Bool` | `Boolean` |
| `VarChar` | `String`（按 UTF-8 字节校验 `maxLength`：`1..65535`） |

> 当字段值为 `NULL` 时，读取结果返回 Java `null`（不会静默转成 `0` 或 `false`）。

---

## JSON 与 ARRAY 字段

完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java)。

- **JSON 字段（`DataType.JSON`）**：
  - 写入和读取统一使用 Gson `JsonElement`，保留对象、数组、数字、字符串及布尔类型，并区分 JSON `1` 与 `"1"`；JSON 对象内的 `null` 成员在写入与读取时完整保留。
  - 单个 `JSON` 值序列化后上限为65,536 UTF-8字节；禁止 `NaN`/`Infinity` 和循环引用。十进制整数若超出有符号 64 位整数范围会在写入前拒绝；暂不支持为 `JSON` 字段设置默认值。
- **ARRAY 字段（`DataType.Array`）**：
  - 定义时须同时指定 `elementType` 与 `maxCapacity`（`1..4096`）。元素支持 `Bool`、`Int8`/`16`/`32`/`64`、`Float`/`Double` 与 `VarChar`（须同时指定 `maxLength`）。
  - 数组字段本身可设置 `isNullable(true)`（允许整列为空时返回 Java `null`），但数组元素不允许为 `null` 或嵌套子数组；允许写入空数组 `[]`，不支持设置字段默认值。
  - 读取时返回按元素类型解码的类型化 `List`（`Int64` 元素为 `Long`，其他整型元素为 `Integer`，浮点保持 `Float`/`Double`）。

---

## 动态字段

开启 `enableDynamicField`（显式 Schema 调用 `schema.setEnableDynamicField(true)` 或快建设置 `.enableDynamicField(true)`）后，实体中未在 Schema 声明的键将存入动态字段空间（完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java)）：

- 静态声明字段优先级始终高于动态字段；`Int64` 与 `VarChar` 主键均支持 `autoID=true`：`Int64` AutoID 写入时必须省略主键；`VarChar` AutoID 支持整批省略（由独立序列自动生成）或整批显式传入主键（同批不可混用）。
- 动态值遵循与 `JSON` 相同的64 KiB序列化大小、有限数值和整数可表示性约束；动态整数读取返回 `Long`，小数返回 `Double`，嵌套结构返回 `JsonElement`。
- **投影外观区别**：
  - 在 `get` / `query` 中使用默认 `["*"]` 或 `["$meta"]` 时，动态键直接平铺展开到返回的 `entity` Map 中；
  - 在 `search` 中使用 `["*"]` 或 `["$meta"]` 时，动态键会封装在 `$meta` 容器（`JsonObject`）内；在 `outputFields` 中直接列出具体的顶层动态键名时，两者均直接返回对应键的值（不存在的键自动省略）。

---

## 低精度向量

| 向量字段类型 | 插入格式（`JsonObject` 值） | 查询请求向量对象 | 投影返回 | 存储精度说明 |
| --- | --- | --- | --- | --- |
| `Float16Vector` | 长度为 `dimension * 2` 的小端 IEEE FP16 字节 JSON 数组 | `Float16Vec`（或 `FloatVec`） | 独立 `ByteBuffer` | 解码为 `vector(dimension)`，高维 HNSW 使用 halfvec 表达式 |
| `BFloat16Vector` | 长度为 `dimension * 2` 的小端 BF16 字节 JSON 数组 | `BFloat16Vec`（或 `FloatVec`） | 独立 `ByteBuffer` | 保留 BF16 量化与动态范围 |

- **构建与解码建议**：写入前请先使用官方 `Float16Utils.f32VectorToFp16Buffer` / `f32VectorToBf16Buffer` 将浮点数组转换为小端字节，再序列化为字节数组；读取返回小端 `ByteBuffer`，如需还原为 `List<Float>` 可调用 `Float16Utils.fp16BufferToVector` / `bf16BufferToVector`（注意上述官方工具会重置 buffer 的 position，如需保留请传入 `buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)`）。
- **检索对象精度差异**：使用 `FloatVec` 查询 `BFloat16Vector` 字段时，按 32 位浮点截断低 16 位方式对齐；而使用 `BFloat16Vec(List<Float>)` 时按官方工具四舍五入量化。需要严格控制量化精度时建议统一使用 `BFloat16Vec`。完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java)。

---

## 二进制向量

- `BinaryVector` 的 `dimension` 按**比特位数**设置，须为 8 的倍数。Java 创建时范围为 `8..32768`，读取共享集合时支持至 83,886,080 位。物理二进制索引上限为 64,000 位。共享集合中的 FP16 和 BF16 字段可以为空。
- 插入时需传入长度为 `dimension / 8` 的字节 JSON 数组，每字节按高位到低位展开存储，读取与搜索投影时按原始字节序列还原为独立 `ByteBuffer`（完整保留前导零与符号位）。
- 搜索时传入 `new BinaryVec(byte[])` 或 `ByteBuffer`。完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java)。

---

## 稀疏向量的坐标与显式零项

- **格式与容量限制**：`SparseFloatVector` 在 Schema 中不设置 `dimension`。写入时传入键为 0 基坐标字符串、值为权重的 JSON 对象（例如 `{"0": 1, "2": -2, "7": 0}`）；搜索时传入 `new SparseFloatVec(SortedMap<Long, Float>)`。
- **边界约束**：每条稀疏向量最多包含 `32,768` 个坐标（含显式零），其中最多 `16,000` 个非零项。坐标从 0 起，必须小于共享集合中该字段的实际容量（默认 10 亿），所有权重必须为有限浮点数（允许正负值）。坐标超出上述范围或包含非有限值会在写入前拒绝。
- **显式零值保留**：SDK 在存储和读取时完整保留输入中的显式零值条目（如上述坐标 `7`）；进行精确 IP 或稀疏检索时，零值项不影响正负内积计算结果。投影读取返回 `SortedMap<Long, Float>`。完整示例见 [`examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java`](../../examples/src/main/java/org/opengauss/milvus/example/ExampleSearch.java)。

---

## BM25 与多向量集合说明

- **BM25 生成字段**：由 `FunctionType.BM25` 自动关联文本输入字段与逻辑输出字段。输入文本遵循普通 `VarChar` 编码与 `nullable`/`default` 规则；生成的 `SparseFloatVector` 输出仅作逻辑索引绑定身份，不作为可写入或可投影列暴露，也不可用于普通稀疏向量检索。
- **多向量字段**：单集合最多支持 4 个独立向量字段，各字段的维度、数据类型、字节序及索引配置相互独立校验与检索；执行 `search` 或 `searchIteratorV2` 时必须通过 `annsField` 明确指定目标向量字段。
