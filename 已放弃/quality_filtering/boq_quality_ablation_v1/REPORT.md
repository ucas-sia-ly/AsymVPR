# DINOv2-BoQ 审核消融

仅 MS Loss；无额外相机退化、无蒸馏。所有组同初始化、真实地点池、P64/K4、8:1实际曝光预算（真实组除外）、10轮相同更新数。
主要比较固定第10轮；夜间开发集最佳权重作为辅助报告。MSLS/Pitts30k 与 SVOX night TRAIN开发集分开报告；不运行 test 来选方案。
单seed2024只能筛选候选，不能声称跨seed稳定有效。随机数量对照按城市×风格匹配严格审核组数量。

| 组 | 生成图数 | 状态 | 最终 night-dev R@1 | 最终 MSLS R@1 |
|---|---:|---|---:|---:|
| 纯真实图 | 0 | completed | 93.13572542901716 | 92.7027027027027 |
| 全部生成图 | 58885 | completed | 95.00780031201248 | 92.56756756756756 |
| 仅几何审核 | 56598 | completed | 94.22776911076443 | 92.7027027027027 |
| 仅夜间语义审核 | 56917 | completed | 94.85179407176287 | 92.83783783783784 |
| 几何＋夜间语义 | 54727 | completed | 95.16380655226209 | 92.83783783783784 |
| 再加DINO，仅去Reject | 53702 | completed | 94.85179407176287 | 92.7027027027027 |
| 再加DINO，去Reject与Unknown | 36399 | completed | 95.47581903276131 | 92.56756756756756 |
| 随机保留同等数量 | 36399 | completed | 94.69578783151326 | 92.56756756756756 |

判读：all 对 real 检验生成数据总体作用；geometry/weather/base 拆分几何与夜间语义；drop_reject 对 base 检验DINO增量；pass_only 对 drop_reject 检验Unknown去留；pass_only 对 random_pass_size 检验审核质量与单纯减量的差别。
保存逐查询预测、命中、精确配对McNemar、Holm校正及配对bootstrap区间；同一验证集反复选优会过拟合，最终结论需独立seed/数据复核。

## 固定预算逐查询配对（R@1）

| 数据集 | 对比 | 净提升pp | 修好/改坏 | McNemar p | Holm p |
|---|---|---:|---:|---:|---:|
| svox-night-dev | all − real | 1.872 | 15/3 | 0.007538 | 0.1583 |
| svox-night-dev | geometry − all | -0.780 | 2/7 | 0.1797 | 1 |
| svox-night-dev | weather − all | -0.156 | 2/3 | 1 | 1 |
| svox-night-dev | base − all | 0.156 | 4/3 | 1 | 1 |
| svox-night-dev | drop_reject − base | -0.312 | 2/4 | 0.6875 | 1 |
| svox-night-dev | pass_only − drop_reject | 0.624 | 8/4 | 0.3877 | 1 |
| svox-night-dev | pass_only − random_pass_size | 0.780 | 9/4 | 0.2668 | 1 |
| msls-val | all − real | -0.135 | 3/4 | 1 | 1 |
| msls-val | geometry − all | 0.135 | 2/1 | 1 | 1 |
| msls-val | weather − all | 0.270 | 3/1 | 0.625 | 1 |
| msls-val | base − all | 0.270 | 2/0 | 0.5 | 1 |
| msls-val | drop_reject − base | -0.135 | 0/1 | 1 | 1 |
| msls-val | pass_only − drop_reject | -0.135 | 2/3 | 1 | 1 |
| msls-val | pass_only − random_pass_size | 0.000 | 5/5 | 1 | 1 |
| pitts30k-val | all − real | 0.105 | 41/33 | 0.416 | 1 |
| pitts30k-val | geometry − all | 0.013 | 20/19 | 1 | 1 |
| pitts30k-val | weather − all | 0.053 | 21/17 | 0.6271 | 1 |
| pitts30k-val | base − all | 0.066 | 22/17 | 0.5224 | 1 |
| pitts30k-val | drop_reject − base | 0.000 | 18/18 | 1 | 1 |
| pitts30k-val | pass_only − drop_reject | -0.053 | 24/28 | 0.6778 | 1 |
| pitts30k-val | pass_only − random_pass_size | 0.131 | 37/27 | 0.2604 | 1 |
