# Decision model comparison (20261102_234301)

20 synthetic menus x 10 dishes; 197 samples scored; 3 true dishes lost by stage 1 (qwen3.5-4b, prompt 2.1). Chance top-1 = 0.10.

| decider | top-1 | top-3 | MRR | latency s |
|---|---|---|---|---|
| siglip siglip2-base-patch16-256 [name] | 0.817 | 0.944 | 0.883 | 0.26 |
| siglip siglip2-base-patch16-256 [oracle names] | 0.812 | 0.944 | 0.881 |  |
| siglip siglip2-base-patch16-256 [name+desc] | 0.782 | 0.939 | 0.865 |  |
| qwen judge (logprobs) | 0.701 | 0.853 | 0.796 | 0.27 |
| d1 (choice) | 0.579 | 0.822 | 0.722 | 0.27 |
| d1 (yes/no) | 0.569 | 0.822 | 0.712 |  |
