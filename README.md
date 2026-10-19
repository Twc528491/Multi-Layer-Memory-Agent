# 数据结构课程项目

小组协作的数据结构课程作业仓库。

## 目录约定

| 路径 | 说明 |
| --- | --- |
| `src/` | 源代码 |
| `tests/` | 测试代码 |
| `docs/` | 报告、设计文档、图表 |
| `data/` | 测试数据集（大文件请谨慎提交） |

> 约定在建立实际目录后按需补充；`.gitignore` 已排除各语言的构建产物和 IDE 配置。

## 协作流程

1. `git pull` 同步最新代码
2. 在功能分支上开发：`git switch -c feature/你的模块`
3. 提交前运行测试，写清 commit message
4. 推送分支并创建 Pull Request，待组员 review 后合并到 `main`

### 提交信息规范

```
<类型>: <简短说明>

类型：feat / fix / docs / test / refactor / chore
示例：feat: 实现二叉搜索树的插入与删除
```

### 避免冲突

- 每次开始编码前先 `git pull --rebase`
- 不要直接向 `main` 强推
- 手上有未提交改动时，先 `git stash` 再 pull

## 环境要求

- Git 2.30+
- 编译/运行环境按所选语言补充（C/C++ 或 Java 或 Python）

## 成员

- DavidTao2233
- （待补充）
- （待补充）
