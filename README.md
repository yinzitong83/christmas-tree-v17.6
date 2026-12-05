# christmas-tree-v17.6

圣诞树 2.0 的网页版（由 `christmas_tree_v17.6.py --export-html` 导出，单文件、无需构建）。

## 直接看
打开 `index.html` 即可。在线版：GitHub Pages（`main` 分支根目录）。

## 交互
- 鼠标拖拽旋转、滚轮缩放
- 点击/张开手：粒子爆散；合拢：回到圣诞树
- `D` 演示模式，`R` 录屏

## 重新生成
```bash
pip install numpy pillow
python christmas_tree_v17.6.py --export-html
```

## 部署
Settings → Pages → Source: `Deploy from a branch` → `main` / `(root)`。