# 划分 train/oot 脚本方法论

> 来源: methodology | 时间: 20260519_232452

## 划分 train/oot 脚本

### 用途
当样本没有预先指定的 train/oot 标记列时，或需要手动重新划分时使用。

### 核心逻辑
按客群（user_type）逐客群划分：
1. 每个客群取最后一个（或最后两个）月份作为 OOT，其余月份作为 train
2. 如果 OOT 样本量不足该客群总量的 10%，则自动扩展到 2 个月作为 OOT
3. 样本量 < 2000 的客群不做划分，整群保留

### 实现参考
> 代码实现见 skills/common/train_oot_skill.py
