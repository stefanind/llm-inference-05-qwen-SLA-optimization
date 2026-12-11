## gptq mlp gs16 embed int4 gs32

| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 344.20 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation    | 906.71 MiB           | -                      | -      |
| Perplexity              | 19.051 (1.057x FP16) | <= 18.919 (1.05x FP16) | FAIL   |
| p95 time to first token | 80.32 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 57.66 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |  

