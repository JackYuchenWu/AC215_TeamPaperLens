# Decision model comparison (20261102_235049)

20 synthetic menus x 10 dishes; 197 samples scored; 3 true dishes lost by stage 1 (qwen3.5-4b, prompt 2.1). Chance top-1 = 0.10.

| decider | top-1 | top-3 | MRR | latency s |
|---|---|---|---|---|
| siglip siglip2-so400m-patch16-384 [name+desc] | 0.843 | 0.934 | 0.899 |  |
| siglip siglip2-so400m-patch16-384 [oracle names] | 0.843 | 0.944 | 0.899 |  |
| siglip siglip2-so400m-patch16-384 [name] | 0.832 | 0.944 | 0.895 | 2.14 |
