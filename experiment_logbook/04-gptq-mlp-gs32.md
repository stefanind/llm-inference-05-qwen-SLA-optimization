## gptq group size of 32 on the mlps

| Metric                             | Measured             | Candidate target       | Result |
| ---------------------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights               | 382.58 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation               | 660.98 MiB           | -                      | -      |
| Perplexity                         | 18.973 (1.053x FP16) | <= 18.919 (1.05x FP16) | FAIL   |
| Median run p95 time to first token | 68.62 ms             | <= 300 ms              | PASS   |
| Median run p95 decode time         | 48.93 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests                 | 300 / 300            | 300 / 300              | PASS   |

The perplexity is now SO close (0.003x off). Since it is still under our strict requirement, I have to investigate into how we can squeeze out a little more performance for little cost of implementation, i.e., what can be cheaply done to gain a little more performance. 

After looking at some research results, there is a paper claiming that the calibration data matters a lot for gptq performance (https://arxiv.org/html/2510.10618). They decided to use C4 English train as a calibration source rather than WikiText (what I am using) and they gained   0.36 perplexity points. Therefore, this is a great starting point before doing any ablation experiments to determine what quantizations contribute most to perplexity and then having to do more advanced quantizations (e.g., activation ordering with static groups, scale searching, etc.).  

So I will proceed by using C4 English train for my calibration data, rerun the experiment, and hopefully see the perplexity drop below the requirement. Then I can start working on the decode throughput with optimal kernels. 

