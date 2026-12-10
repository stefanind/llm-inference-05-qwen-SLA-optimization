## gptq mlp gs 16 diagnostic

| Metric               | Measured             | Candidate target       | Result |
| -------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights | 401.29 MiB           | <= 384.00 MiB          | FAIL   |
| Perplexity           | 18.774 (1.042x FP16) | <= 18.919 (1.05x FP16) | PASS   |

This shows proof that a group size of 16 on the MLP weights will bring the perplexity below our requirement. Therefore, the diagnostic run was successful. So now I will simply continue by changing the tied embedding weights to INT4 with a group size of 32 and then measure the perplexity once again. I expect, based on the evidence before that changing the tied embedding group size had negligible effect, that this change of making the embeddings INT4 with a group size of 32 won't lead to the perplexity suffering too much. Hence, the requirement of memory and perplexity will be satisfied!  