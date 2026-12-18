# JSON、动态字段与部分更新

> **迁入阶段**：本文客户端能力随 PR2～PR3 迁入后可用；文中 `examples/` 完整示例待 PR4 迁入后可运行。准备步骤见 [安装指南](01_Installation.md)。

本指南介绍结构化 `JSON` / `ARRAY` 字段、动态字段（`enableDynamicField`）的读写外观差异，以及部分字段更新（`partialUpdate`）和数组元素局部追加/移除操作。字段定义与类型转换细节参见 [Milvus 对象转换规则](12_Milvus_Object_Conversion_Rules.md)，路径过滤语法参见 [JSON、ARRAY 与动态条件](05_Query_Search.md#jsonarray-与动态条件)。

## JSON、数组与动态字段外观

- **声明 `JSON` 字段**：使用 Gson `JsonElement` 写入与返回，完整保留数字、字符串（`1` 与 `"1"` 严格区分）、布尔、数组、嵌套对象以及对象内的 `null` 成员；Int64 整数不经过 `double` 转换。声明 `JSON` / `ARRAY` 字段目前不支持设置 Schema 默认值。
- **声明 `ARRAY` 字段**：读取返回按 `elementType` 解码的类型化 `List`。
- **动态字段（`enableDynamicField`）**：写入未在 Schema 中声明的顶层键会自动存入动态对象。注意读取外观差异：
  - 在 `get` / `query` 中使用默认通配 `["*"]` 或 `["$meta"]` 时，动态键会直接展开到 `entity` 中；
  - 在 `search` 中使用 `["*"]` 或 `["$meta"]` 时，动态键会保留在 `$meta` 容器（`JsonObject`）内；在 `outputFields` 中显式指定具体动态键名时直接返回对应键的值。

> 动态字段中缺失的键在读取时省略；显式存为 JSON `null` 的成员在读取时返回 Java `null`（过滤条件 `exists` 对 JSON `null` 返回 `false`）。

## 完整替换与部分更新对比

| 特性 | 完整 `upsert`（`partialUpdate=false`） | 部分更新（`partialUpdate=true`） |
| --- | --- | --- |
| 未传入的声明字段 | 重新按 `defaultValue` / `nullable` 规则覆盖 | **保留**该实体原有的字段值（显式传 `null` 仍触发空值/默认值规则） |
| 动态字段 | 整体替换，旧实体独有动态键被清除 | **合并保留**旧动态键，新传入键覆盖同名旧键 |
| `JSON` / 常规 `ARRAY` | 整体替换 | 整体替换（如需增量修改数组请配合 `fieldOps`） |
| AutoID 集合处理 | 传原主键定位，生成并**返回新主键** | 仅更新已存在目标并**保留原主键**；目标不存在时拒绝整批 |

### 部分字段更新示例

执行部分更新要求集合（及目标分区）处于已加载状态，每行数据均须传入主键；同一批次内各行声明的更新字段集合须保持一致，动态键允许按行不同；同批内不允许出现重复主键：

```java
JsonObject patch = new JsonObject();
patch.addProperty("id", 1L);
patch.addProperty("title", "partial");

UpsertResp result = client.upsert(UpsertReq.builder()
        .collectionName(name)
        .partialUpdate(true)
        .data(Collections.singletonList(patch))
        .build());
```

## 数组元素增量操作（`fieldOps`）

配合 `partialUpdate(true)` 使用官方 `UpsertReq.FieldPartialUpdateOp`，支持对已声明的 `ARRAY` 字段执行增量追加或按值移除元素（完整示例见 `examples/src/main/java/org/opengauss/milvus/example/ExampleCrud.java`）：

```java
UpsertReq.FieldPartialUpdateOp appendOp = UpsertReq.FieldPartialUpdateOp.builder()
        .fieldName("numbers")
        .opType(UpsertReq.FieldPartialUpdateOp.OpType.ARRAY_APPEND)
        .build();

JsonObject patch = new JsonObject();
patch.addProperty("id", 1L);
patch.add("numbers", JsonParser.parseString("[2,3]"));

client.upsert(UpsertReq.builder()
        .collectionName(name)
        .partialUpdate(true)
        .fieldOps(Collections.singletonList(appendOp))
        .data(Collections.singletonList(patch))
        .build());
```

| `OpType` | 行为说明 |
| --- | --- |
| `REPLACE` | 同常规部分更新，整体替换目标字段值（不可对主键字段操作） |
| `ARRAY_APPEND` | 仅用于 `ARRAY` 字段；将传入数组元素按顺序追加至旧数组末尾（保留重复值；旧值为 `NULL` 时视为空数组追加） |
| `ARRAY_REMOVE` | 仅用于 `ARRAY` 字段；移除旧数组中与传入值相等的全部元素，保留其余元素顺序 |

- **约束说明**：
  - `fieldOps` 仅可与 `partialUpdate=true` 搭配使用，每个操作指定的字段必须在当批 `data` 每行中提供有效值（`ARRAY_APPEND` / `ARRAY_REMOVE` 须传入非 `null` 数组）。
  - 计算后的结果数组仍受 `maxCapacity`、元素类型、字符串长度与数值有限性限制；整批合并与写入在同一事务内完成，任何一行校验或执行失败均整体回滚。
  - 对于启用了 `autoID(true)` 的集合，`partialUpdate=true` 仅更新已存在记录；若需要插入新记录并生成自动主键，请使用完整 `upsert`（`partialUpdate=false`）。

JSON 与动态字段保留序列化后65,536 UTF-8字节上限；数值须有限，展开后整数须适合有符号64位投影，循环引用须先消除。VARCHAR.max_length 和 ARRAY.max_capacity 仍按字段定义校验。
