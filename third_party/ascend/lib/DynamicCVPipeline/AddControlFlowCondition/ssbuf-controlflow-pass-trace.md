# ssbuf 控制流改写（applySsbufControlFlow）逐 pass IR 推演

> 说明：本文 IR 依据 `bishengir/lib/Dialect/HIVM/Transforms/SsbufControlFlow/` 下各 pass
> 的源码逻辑，对你给出的 `@fwd_kernel_mix_aic` / `@fwd_kernel_mix_aiv` 逐步推演得到。
> 为便于阅读，SSA 值用**符号名**（`%bc_cube`、`%intra` 等）代替编译器的数字编号，
> 指令种类、控制流结构、属性变化与真实输出一致；具体编号以实际编译为准。

## 0. 输入结构与依赖分析

### 0.1 两个 func 的初始形态

- `@fwd_kernel_mix_aic`（func_core_type = AIC），主循环 `scf.for %i`，1 个 iter_arg `%n0`
  - **scope_cube**（CUBE）：`fixpipe` 写 `buf_a` + `sync_block_set [FIX→V] flag=1`，带
    `ssbuffer_outs = [{dep_id=1, multi_buffer=2}]`
  - **scope_skel**（VECTOR）：只有 `annotation.mark`，无 ins/outs —— 这是 SplitMixKernel
    留在错误核上的骨架（VECTOR scope 出现在 AIC 函数里）
- `@fwd_kernel_mix_aiv`（func_core_type = AIV），主循环 `scf.for %i`，2 个 iter_arg `%n0,%n1`
  - **scope_v1**（VECTOR）：`sync_block_wait [FIX→V] flag=1` + `copy`，带
    `ssbuffer_ins=[{dep_id=1, mb=2}]`、`ssbuffer_outs=[{dep_id=2, mb=3}]`
  - **scope_v2**（VECTOR）：`addi %n1`，带 `ssbuffer_ins=[{dep_id=2, mb=3}]`

### 0.2 依赖配对（InitDependentMap 将要算出的结果）

| dep_id | producer（outs） | consumer（ins） | 核关系 | 类型 | 槽位 |
|---|---|---|---|---|---|
| 1 | scope_cube（CUBE） | scope_v1（VECTOR） | 不同核 | **cross-core** | mb=2 |
| 2 | scope_v1（VECTOR） | scope_v2（VECTOR） | 同核同 loop | **intra-core** | mb=3 |

由此得到：`crossCoreBufferCount = 2`，`intraCoreBufferCount = 3`，
if DAG 为 `cube1 ──cross──> v1 ──intra──> v2`。深度最大为 2，**没有 depth-3 节点，flowOpt 不触发**。

### 0.3 八个阶段总览（SsbufControlFlow.cpp:45）

| # | 阶段 | 是否改 IR | 核心动作 |
|---|---|---|---|
| 1 | createIfOps | 是 | scope → 常量 true 的 scf.if；删异核骨架 |
| 2 | processWhileCondArgs | 否（本例全是 for） | while 条件参数复制，for 空转 |
| 3 | initDependentMap | 否（纯分析） | 建 cross/intra group、DAG、buffer count |
| 4 | updateLoopOps | 是 | 加 block counter / intra 变量 iter_arg；插 PIPE_S flag15 同步 |
| 5 | updateIfConds | 是 | 分配 ssbuf 计数器；if 条件换成真实谓词并重建 |
| 6 | updateLoopIterTimes | 是 | 拉长 for 上界；归纳变量替换为 block counter |
| 7 | moveEpilogueWaitsBeforeSetCtrl | 否（无 set_ctrl） | epilogue wait 前移 |
| 8 | clearSsbufAttrs | 是（仅属性） | 删除 ssbuffer 系列标签 |

---

## 1. createIfOps：scope 变成 scf.if，异核骨架被删除

源码：`CreateIfOps.cpp`。每个保留的 ssbuf scope 转成**条件恒为 true** 的 `scf.if`：
then 块放原 scope 全部 op，then yield 取原 `scope.return` 的值；else yield 取主循环对应的
iter_arg（`findIterArgInMainLoop`）。scope 的 discardable 属性（含 ssbuf 标签、no_inline、
loop_core_type）整体搬到 if 上。`isOtherCoreSkeleton` 命中的 scope 直接 erase。

### AIC：scope_skel 被删，scope_cube → if_cube1（1 个 result）

```mlir
func.func @fwd_kernel_mix_aic() {
  %c0 = arith.constant 0 : i32
  %c64 = arith.constant 64 : i32
  %buf_a = hivm.hir.pointer_cast(...) : memref<64x32xf32, #hivm.address_space<ub>>
  scf.for %i = %c0 to %c64 step %c64 iter_args(%n0 = %c0) -> (i32) {
    %true = arith.constant true
    %a = scf.if %true -> (i32) {
      hivm.hir.fixpipe ins(%l0c : ...) outs(%buf_a : ...)
      hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 1
      %next = arith.addi %n0, %c64 : i32
      scf.yield %next : i32                       // then: 原 scope.return
    } else {
      scf.yield %n0 : i32                         // else: 对应 iter_arg
    } {hivm.loop_core_type = #hivm.tcore_type<CUBE>,
       hivm.ssbuffer,
       hivm.ssbuffer_outs = [{dep_id = 1 : i32, multi_buffer = 2 : i32}],
       no_inline}
    // 原 VECTOR 骨架 scope 已被 erase，此处什么都不剩
    scf.yield %a : i32
  }
  return
}
```

### AIV：两个 scope 各变一个 if（各 1 个 result）

```mlir
func.func @fwd_kernel_mix_aiv() {
  ...
  scf.for %i = %c0 to %c64 step %c64 iter_args(%n0 = %c0, %n1 = %c0) -> (i32, i32) {
    %a = scf.if %true -> (i32) {
      hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 1
      hivm.hir.copy ins(%buf_a : ...) outs(%dst : ...)
      %next0 = arith.addi %n0, %c64 : i32
      scf.yield %next0 : i32
    } else {
      scf.yield %n0 : i32
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, hivm.ssbuffer,
       hivm.ssbuffer_ins  = [{dep_id = 1 : i32, multi_buffer = 2 : i32}],
       hivm.ssbuffer_outs = [{dep_id = 2 : i32, multi_buffer = 3 : i32}], no_inline}

    %b = scf.if %true -> (i32) {
      %next1 = arith.addi %n1, %c64 : i32
      scf.yield %next1 : i32
    } else {
      scf.yield %n1 : i32
    } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, hivm.ssbuffer,
       hivm.ssbuffer_ins = [{dep_id = 2 : i32, multi_buffer = 3 : i32}], no_inline}

    scf.yield %a, %b : i32, i32
  }
  return
}
```

`info.ifOpsByMainLoop`：AIC loop → `[if_cube1]`；AIV loop → `[if_v1, if_v2]`。

---

## 2. processWhileCondArgs：本例空转

源码：`ProcessWhileCondArgs.cpp`。该 pass 只为 `scf.while` 给每个 if 复制 before-region 条件参数
（记录到 `whileBlockArgMap`）。本例两个主循环都是 `scf.for`，**不产生任何改动，IR 同上**。

---

## 3. initDependentMap：纯分析，IR 不变

源码：`InitDependentMap.cpp`。读取 if 上的 `ssbuffer_ins/outs`，按 dep_id 配对，产出
（写入 `ControlFlowConditionInfo`，不落 IR）：

```
crossCoreBuffers[0] = { consumer = if_v1, producer = (if_cube1, bufferCount=2) }
intraCoreBuffers[AIV_for][0] = { consumer = if_v2, producer = (if_v1, bufferCount=3) }
crossCoreBufferCount = 2
intraCoreBufferCount = 3
ifBlockDAG: if_cube1 ->(cross)-> if_v1 ; if_v1 ->(intra)-> if_v2
flowOptIfOpPairs = {}      // 最深 depth=2，未达到 targetDepth=3
```

---

## 4. updateLoopOps：加 iter_arg + 插 PIPE_S(flag15) 同步

源码：`UpdateLoopOps.cpp`。两件事：

1. **追加 iter_arg**（`addBlockCountersAndInnerDepConds`）：`scf.for` 每个 ssbuf if 配一个
   block counter（初值 = 循环下界 0）；每个 intra-core group 配一个条件变量（初值 0）。
2. **插 cube-first 的 (S,S) 同步**，固定 `flag = 15`（`kPipeSFlagId`），两边 pipe 都是 PIPE_S：
   - VECTOR 主循环：循环**前** set，循环体开头 wait、yield 前 set；
   - CUBE 主循环：循环体开头 wait、yield 前 set，循环**后** wait。

### AIC：iter_arg 从 1 个增到 2 个（新增 block counter `%bc_cube`）

```mlir
func.func @fwd_kernel_mix_aic() {
  ...
  // CUBE 不在循环前 set；循环结束后再 wait
  scf.for %i = %c0 to %c64 step %c64
      iter_args(%n0 = %c0, %bc_cube = %c0) -> (i32, i32) {
    hivm.hir.sync_block_wait[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 15   // 体开头 wait
    %a = scf.if %true -> (i32) { /* fixpipe; set flag=1; yield next */ }
       else { scf.yield %n0 : i32 } {...ssbuffer_outs dep1...}
    hivm.hir.sync_block_set[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 15    // yield 前 set
    scf.yield %a, %bc_cube : i32, i32
  }
  hivm.hir.sync_block_wait[<CUBE>, <PIPE_S>, <PIPE_S>] flag = 15     // 循环后 wait
  return
}
```

### AIV：iter_arg 从 2 个增到 5 个（2 个 block counter + 1 个 intra 变量）

```mlir
func.func @fwd_kernel_mix_aiv() {
  ...
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15    // 循环前 set
  scf.for %i = %c0 to %c64 step %c64
      iter_args(%n0 = %c0, %n1 = %c0,
                %bc_v1 = %c0, %bc_v2 = %c0,   // 两个 if 各一个 block counter
                %intra = %c0) -> (i32, i32, i32, i32, i32) {        // intra dep2 条件变量
    hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
    %a = scf.if %true -> (i32) { /* wait flag1; copy; yield next0 */ } else {...}
    %b = scf.if %true -> (i32) { /* addi n1; yield next1 */ } else {...}
    hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
    scf.yield %a, %b, %bc_v1, %bc_v2, %intra : i32, i32, i32, i32, i32
  }
  return
}
```

记录：`blockCounters = {AIC:[1], AIV:[2,3]}`，`innerDepConds = {AIV:[4]}`。

---

## 5. updateIfConds：分配 ssbuf 计数器 + 真实条件 + 重建 if

源码：`UpdateConditionInfo.cpp`。这是改动最大的一步。

### 5.1 allocSSBuffer：在函数入口建 ssbuf 信用计数器并清零

跨核计数器放在 ssbuf 地址空间，每个 cross group 占两个 vector bank
（`kVectorCount=2`，bank 偏移 `kVectorSsbufOffset=1024`，组内偏移 `kValueSsbufOffset=4`）。
group 0 的两个地址是 **0 和 1024**。两个 func 都会各建一对并 store 0；CUBE 额外保存指针，
VECTOR 读时用 `get_sub_block_idx` 定位自己的 bank。

```mlir
// 两个 func 入口都有（AIC 额外把指针留在 info 里）
%addr0    = arith.constant 0 : i64
%addr1024 = arith.constant 1024 : i64
%ss0  = hivm.hir.pointer_cast(%addr0)    : memref<i32, #hivm.address_space<ssbuf>>
%ss1  = hivm.hir.pointer_cast(%addr1024) : memref<i32, #hivm.address_space<ssbuf>>
%zero = arith.constant 0 : i32
memref.store %zero, %ss0[]
memref.store %zero, %ss1[]
```

谓词规则（`addCrossCoreConditions` / `setSlotCondition`）：

- **consumer（ins）**：信用 `> 0` 才执行，then 里把计数器 `-1`；
- **producer（outs）**：信用 `< multi_buffer` 才执行，then 里 `+1`；
- 跨核用 ssbuf 内存计数器（CUBE 读两个 bank、VECTOR 读自己 bank）；核内用循环 iter_arg；
- for 再叠加一个 block counter 上界条件 `bc < upperBound`。

### 5.2 AIC 的 if_cube1：dep1 的 producer，条件 = 两 bank 都 < 2 且 bc < 64

if 结果从 1 个变成 2 个（原值 + block counter 的新值）。

```mlir
%a:2 = scf.if %cond_cube -> (i32, i32) {
  // —— then：原业务 op ——
  hivm.hir.fixpipe ins(%l0c : ...) outs(%buf_a : ...)
  hivm.hir.sync_block_set[<CUBE>, <PIPE_FIX>, <PIPE_V>] flag = 1
  %next = arith.addi %n0, %c64 : i32
  // —— producer 信用 +1（两个 bank 各加一次）——
  %ld0 = memref.load %ss0[]  attributes {memref_ext_volatile}
  memref.store arith.addi %ld0, %c1, %ss0[]
  %ld1 = memref.load %ss1[]  attributes {memref_ext_volatile}
  memref.store arith.addi %ld1, %c1, %ss1[]
  // —— yield：原值，block counter + step ——
  %bc_next = arith.addi %bc_cube, %c64 : i32
  scf.yield %next, %bc_next : i32, i32
} else {
  scf.yield %n0, %bc_cube : i32, i32
} {...ssbuffer_outs dep1...}

// 条件（示意，CUBE 读两个 bank）：
//   %c = (load ss0 < 2) & (load ss1 < 2) & (%bc_cube < 64)
```

### 5.3 AIV 的 if_v1：dep1 consumer（跨核）+ dep2 producer（核内）

读自己 bank 的跨核计数器（地址 = `get_sub_block_idx * 1024 + 0`），并核内变量 `%intra`。
if 结果从 1 个变成 3 个（原值、intra 新值、bc_v1 新值）。

```mlir
%a:3 = scf.if %cond_v1 -> (i32, i32, i32) {
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_FIX>, <PIPE_V>] flag = 1
  hivm.hir.copy ins(%buf_a : ...) outs(%dst : ...)
  %next0 = arith.addi %n0, %c64 : i32
  // dep1 consumer：本 bank 信用 -1
  %ld = memref.load %ss_my[]  attributes {memref_ext_volatile}
  memref.store arith.subi %ld, %c1, %ss_my[]
  // dep2 producer：核内变量 +1
  %intra_inc = arith.addi %intra, %c1 : i32
  %bc1_next  = arith.addi %bc_v1, %c64 : i32
  scf.yield %next0, %intra_inc, %bc1_next : i32, i32, i32
} else {
  scf.yield %n0, %intra, %bc_v1 : i32, i32, i32
} {...ins dep1, outs dep2...}

// 条件：(load ss_my > 0) & (%intra < 3) & (%bc_v1 < 64)
```

### 5.4 AIV 的 if_v2：dep2 consumer（核内），用 if_v1 产出的最新 intra 值

注意核内变量通过 `controlVarToLatestValue` 指向 **if_v1 的结果**（`%a#1`），实现 SSA 串联。

```mlir
%b:3 = scf.if %cond_v2 -> (i32, i32, i32) {
  %next1 = arith.addi %n1, %c64 : i32
  // dep2 consumer：核内变量 -1（操作数是 if_v1 的最新结果 %a#1）
  %intra_dec = arith.subi %a#1, %c1 : i32
  %bc2_next  = arith.addi %bc_v2, %c64 : i32
  scf.yield %next1, %intra_dec, %bc2_next : i32, i32, i32
} else {
  scf.yield %n1, %a#1, %bc_v2 : i32, i32, i32
} {...ins dep2...}

// 条件：(%a#1 > 0) & (%bc_v2 < 64)
```

最后 `updateLoopYield` 把主循环 yield 的 iter_arg 换成各 if 输出的最新值，
使 block counter / intra 变量能跨迭代传递。

---

## 6. updateLoopIterTimes：拉长 for 上界 + 归纳变量下沉为 block counter

源码：`UpdateLoopIterTimes.cpp`。

### 6.1 计算拉伸系数（ComputeMainLoopTimes）

新上界公式（`computeNewLoopUpperBound`）：

```
newUb = lb + step * ( ceil( ceil((ub-lb)/step) * requiredBuffers / x ) + ifCount )
```

- AIC：ifCount=1；跨核 group 的 consumer 在对侧 loop，本侧视角 factor 退化为 {1,1}。
- AIV：ifCount=2；核内 dep2 给出 `requiredBuffers=2, x=3`（consumer idx1 − producer idx0 + 1 = 2），
  跨核 factor {1,1} 交叉比较后本对最终取 **{requiredBuffers=1, x=1}**，两侧共享 `ifCount=max(1,2)=2`。
- 代入：`newUb = 0 + 64 * (ceil(1 * 1 / 1) + 2) = 64 * 3 = 192`。

**两个主循环的上界都从 64 改成 192**（配对的 CUBE/AIV 必须用同一上界，避免一侧先退出而另一侧
仍有 set/wait）。多出来的迭代里，各 if 因 block counter 到达 64 而条件为 false，靠 spin 排空流水线。

### 6.2 重建后的循环骨架（以 AIV 为例）

```mlir
hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
scf.for %i = %c0 to %c192 step %c64                      // 上界 64 -> 192
    iter_args(%n0 = %c0, %n1 = %c0,
              %bc_v1 = %c0, %bc_v2 = %c0, %intra = %c0)
    -> (i32, i32, i32, i32, i32) {
  hivm.hir.sync_block_wait[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
  %a:3 = scf.if %cond_v1 { ... } else { ... }            // 条件里用 %bc_v1
  %b:3 = scf.if %cond_v2 { ... } else { ... }            // 条件里用 %bc_v2
  hivm.hir.sync_block_set[<VECTOR>, <PIPE_S>, <PIPE_S>] flag = 15
  scf.yield %a#0, %b#0, %a#2, %b#2, %b#1 : i32, i32, i32, i32, i32
}
```

### 6.3 replaceForOpCounterInIfOps

把每个 if 内部对循环归纳变量 `%i` 的引用替换成该 if 自己的 block counter（`cntArgs`）。
本例 if 内的 `addi` 用的是 iter_arg（`%n0/%n1`）而非 `%i`，业务 op 也不直接引用 `%i`，
因此**没有额外替换发生**；block counter 仅体现在各 if 的谓词与 then 末尾的 `+step` 上。

### 6.4 while 部分

`UpdateWhileLoopCondition` 只处理 `scf.while`，本例无 while，空转。

---

## 7. moveEpilogueWaitsBeforeSetCtrl：本例空转

源码同 `UpdateConditionInfo.cpp:736`。它把 block 末尾、`set_ctrl` 之后的 epilogue
`sync_block_wait` 挪到 `set_ctrl` 之前。当前 IR 没有 `hivm.set_ctrl`，**不产生改动**。

---

## 8. clearSsbufAttrs：删除 ssbuf 标签

源码：`SsbufControlFlow.cpp:36`。walk 全 module，移除每个 op 上的
`hivm.ssbuffer`、`hivm.ssbuffer_ins`、`hivm.ssbuffer_outs` 三个属性。
`no_inline`、`hivm.loop_core_type` 等其他属性保留。至此后续 pass 不再看到 ssbuf 专属标签，
if 已经是带真实条件的普通 `scf.if`。

```mlir
// 重建后的 if 不再带 ssbuffer*，仅保留例如：
%a:3 = scf.if %cond_v1 -> (i32, i32, i32) { ... } else { ... }
    {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, no_inline}
```

---

## 9. 端到端变化小结

| 维度 | 改写前 | 改写后 |
|---|---|---|
| stage 载体 | `scope.scope`（no_inline） | 条件化的 `scf.if` |
| 异核骨架 | AIC 里残留 VECTOR 空 scope | createIfOps 直接删除 |
| if 条件 | 恒 true | 跨核信用 + 核内变量 + block counter 上界的与/或组合 |
| 循环 iter_arg | AIC 1 个 / AIV 2 个 | AIC 2 个 / AIV 5 个（block counter + intra 变量） |
| 流控状态 | 无 | ssbuf 空间信用计数器（地址 0、1024）+ 核内 iter_arg |
| 跨核启动握手 | 无 | PIPE_S / flag 15，cube-first 的 set/wait 布局 |
| 主循环上界 | 64 | 192（spin 排空，两侧共享上界） |
| 槽位信用语义 | 标签里静态 mb | 运行时 `producer: cnt<mb 则 +1` / `consumer: cnt>0 则 -1` |
| ssbuf 标签 | 挂在 scope 上 | 全部清除，只留普通 scf.if |

### 两条依赖各自的落地方式

- **dep1（CUBE→VECTOR，跨核，mb=2）**：用 ssbuf 地址空间的共享信用计数器。
  CUBE 的 if_cube1 在两 bank `cnt<2` 时生产并 `+1`；VECTOR 的 if_v1 在本 bank `cnt>0` 时
  消费并 `-1`；配合原有业务 `flag=1` 的 FIX→V set/wait 传递实际数据就绪。
- **dep2（VECTOR 内 if_v1→if_v2，核内，mb=3）**：不用内存计数器，用循环 iter_arg `%intra`。
  if_v1 生产 `%intra+1`（限 `<3`），if_v2 消费 `%intra-1`（限 `>0`），通过 if 结果的 SSA
  串联在同一循环内传递，避免额外的跨核访存。