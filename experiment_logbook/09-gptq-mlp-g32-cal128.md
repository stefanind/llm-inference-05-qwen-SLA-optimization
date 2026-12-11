## gptq mlp g32 cal 128

| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 382.58 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation    | 689.06 MiB           | -                      | -      |
| Perplexity              | 18.901 (1.049x FP16) | <= 18.919 (1.05x FP16) | PASS   |
| p95 time to first token | 72.39 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 50.77 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |  

The constraint was met for perplexity! Now I can move on to profiling the decode step to determine exactly where the extra time is coming from. So I will profile both the baseline and the gptq mlp g32 cal 128 checkpoint for decode throughput and determine what is leading to the gain of time per token. Then I can start from there to see what kind of implementations I can do to fix it.  

I hypothesize that the gain in time is from the requantization back to fp16 then computing since this is what typically happens when quantizing. So I assume I will be seeing more CPU overhead and kernels that is causing the increase in time. 