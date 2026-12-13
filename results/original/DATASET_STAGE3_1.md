# 数据设计及预训练审计

完整保留35884条 Stage3 train；新增12000条递归 AST。深度参数0..3，sum/difference/product，子值及叶值受界限约束。零、负数和乘法由目标值分解采样，四位置独立采样，保留20%简单常量抽样概率。不是均匀拓扑或均匀文本家族分布。

新增全部逐条解释器执行并比较 IR/全部状态；继承标签保留原始执行记录及 seal。测试为同生成器独立合成，无独立人工程序。严格隔离指指定复杂常量根拓扑不在训练/验证/开发任何子树中，简单控制常量及小子结构共享。原始英文和IR、词法、整程序/操作数AST交集详见JSON。

```json
{
  "pairwise": {
    "train/validation": {
      "exact_spl": 0,
      "lexical": 0,
      "english": 0,
      "IR": 0,
      "topology": 405,
      "valued_AST": 136,
      "operand_topologies": 472
    },
    "train/development": {
      "exact_spl": 0,
      "lexical": 0,
      "english": 0,
      "IR": 0,
      "topology": 42,
      "valued_AST": 0,
      "operand_topologies": 28
    },
    "train/sealed": {
      "exact_spl": 0,
      "lexical": 0,
      "english": 0,
      "IR": 0,
      "topology": 0,
      "valued_AST": 0,
      "operand_topologies": 4
    },
    "validation/development": {
      "exact_spl": 0,
      "lexical": 0,
      "english": 0,
      "IR": 0,
      "topology": 5,
      "valued_AST": 0,
      "operand_topologies": 28
    },
    "validation/sealed": {
      "exact_spl": 0,
      "lexical": 0,
      "english": 0,
      "IR": 0,
      "topology": 0,
      "valued_AST": 0,
      "operand_topologies": 4
    },
    "development/sealed": {
      "exact_spl": 0,
      "lexical": 0,
      "english": 0,
      "IR": 0,
      "topology": 0,
      "valued_AST": 0,
      "operand_topologies": 4
    }
  },
  "strict_novelty": {
    "multi_nested": {
      "n": 100,
      "designated_novel_expressions": 400,
      "overlap_with_any_train_valid_dev_subtree": 0
    },
    "position_combinations": {
      "n": 100,
      "designated_novel_expressions": 100,
      "overlap_with_any_train_valid_dev_subtree": 0
    },
    "roles_stage_constants": {
      "n": 100,
      "designated_novel_expressions": 347,
      "overlap_with_any_train_valid_dev_subtree": 0
    },
    "strict_tree": {
      "n": 100,
      "designated_novel_expressions": 100,
      "overlap_with_any_train_valid_dev_subtree": 0
    },
    "unseen_semantics_syntax": {
      "n": 100,
      "designated_novel_expressions": 357,
      "overlap_with_any_train_valid_dev_subtree": 0
    }
  },
  "lengths": {
    "train": {
      "n": 47884,
      "max_tokens": 341,
      "unknown": 0
    },
    "validation": {
      "n": 2230,
      "max_tokens": 349,
      "unknown": 0
    },
    "development": {
      "n": 120,
      "max_tokens": 184,
      "unknown": 0
    },
    "sealed": {
      "n": 500,
      "max_tokens": 271,
      "unknown": 0
    }
  },
  "near_duplicate_definition": "Unsigned constant AST, ignoring noun/adjective lexical alternatives and leaf values. Designated novel complete constants absent even as any subtree of train/validation/development. Common simple constants and substructures necessarily shared.",
  "family_counts": {
    "historical": 23244,
    "2": 4601,
    "6": 4802,
    "7": 4745,
    "1": 4711,
    "5": 4660,
    "4": 4534,
    "3": 4602,
    "0": 5002,
    "recursive_ast": 36837
  }
}
```

测试采样在训练前作性能修订：先为每个值建立12个不同未见拓扑的候选池，再组合成程序。提案60%紧凑中性递归链、40%通用递归分解，接受比例见logs/test_pool_generation.json；复杂常量最多58tokens，完整输入最多350tokens。共享候选池导致测试间相关性；不称任意复杂AST的均匀样本。测试seed2026101732，与训练seed分离。原低效整程序拒绝采样未产生封存数据或模型预测，其源码日志保留。


近重复补充审计与详细符号/位置/运算符/深度分布见datasets/additional_audit.json。AST路径运算符Jaccard最大相似度是描述指标，严格未见根拓扑不意味着没有相近子结构。该审计在训练前完成；数据字节未改变。
