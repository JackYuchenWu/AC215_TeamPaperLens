# Decision model comparison (20261103_225637)

20 synthetic menus x 10 dishes; 197 samples scored; 3 true dishes lost by stage 1 (qwen3.5-4b, prompt 2.1). Chance top-1 = 0.10.

| decider | top-1 | top-3 | MRR | latency s |
|---|---|---|---|---|
| clip clip-vit-base-patch16 [oracle names] | 0.766 | 0.919 | 0.851 |  |
| clip clip-vit-base-patch16 [name] | 0.756 | 0.924 | 0.845 | 0.33 |
| clip clip-vit-base-patch16 [name+desc] | 0.756 | 0.878 | 0.832 |  |
| clip clip-vit-base-patch32 [oracle names] | 0.731 | 0.909 | 0.829 |  |
| clip clip-vit-base-patch32 [name] | 0.726 | 0.904 | 0.824 | 0.22 |
| clip clip-vit-base-patch32 [name+desc] | 0.726 | 0.878 | 0.820 |  |
