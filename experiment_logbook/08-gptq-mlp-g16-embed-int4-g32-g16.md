## gptq mlp gs16 embed int4 gs32

| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 344.20 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation    | 906.71 MiB           | -                      | -      |
| Perplexity              | 19.051 (1.057x FP16) | <= 18.919 (1.05x FP16) | FAIL   |
| p95 time to first token | 80.32 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 57.66 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |  



## gptq mlp gs16 embed int4 gs16


| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 352.31 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation    | 915.02 MiB           | -                      | -      |
| Perplexity              | 19.018 (1.056x FP16) | <= 18.919 (1.05x FP16) | FAIL   |
| p95 time to first token | 80.21 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 57.60 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |


Results proved unfruitful and my expectation was not met. It seems that changing the embeddings from INT8 to INT4 was much more harmful than I thought. After seeing these results, it makes sense too since I have done experiments in other projects where the biggest perplexity changes come from the change from INT8 to INT4 so this was a reminder of that. 

Now I am in a position of how to decide what is best to do next, as it is unclear to me. I will start with the experiment where I had the best performance, which is INT8 on the embeddings (no group size) and a group size of 32 on the MLPs at INT4 with the WikiText calibration data. The results are in the table below. 

| Metric                             | Measured             | Candidate target       | Result |
| ---------------------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights               | 382.58 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation               | 660.98 MiB           | -                      | -      |
| Perplexity                         | 18.973 (1.053x FP16) | <= 18.919 (1.05x FP16) | FAIL   |
| Median run p95 time to first token | 68.62 ms             | <= 300 ms              | PASS   |
| Median run p95 decode time         | 48.93 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests                 | 100 / 100            | 100 / 100              | PASS   |  

There is a couple ways to go:  
- I can do a damping sweep to see if that adjusts performance slightly.
- I can ablate different MLP blocks to see where perplexity is most sensitive and then group size 16 for a selected few.  
- I can do activation ordering for the GPTQ algorithm with static groups (it prioritizes adjusting columns with the highest Hessian diagonal while keeping the reorganized columns associate with their original group scale). 
- I can sweep larger amounts of calibration tokens to see if perplexity decreases with more data. 

I am now thinking of what makes the best sense given what I know and what is the cheapest implementation. 
- For a damping sweep, this could in theory find a slightly better perplexity by subtlety reducing or increasing the damping factor. I'd sweep for values between 0.001 and 0.2. Too low and the matrix becomes ill-conditioned, leading to possibly large weight corrections, hence, it may generalize unwell to the validation set (larger perplexity). Too high and the matrix begins to approach regular round-to-nearest quantization since a large factor removes second order info. Actually, a good possible experiment is to do a two dimensional sweep using various damping choices and different calibration dataset samples. More data could mean a lower damping factor which could in turn keep more second order information since the matrix will be better conditioned, hence, better weight updates which leads to better outputs (lower perplexity). 
- For the ablation experiments, this takes a lot of time and compute, something I do not necessarily have because I use free colab T4's. I'd like to use this last given my current situation. 
- Activation ordering with static groups is also highly feasible, and it would be quickly implemented and the experiment could be run immediately. The potential upside is that this could also squeeze out a little performance without changing anything else. 
- Using sweeps of different amounts of calibration tokens is also highly feasible, and my intuition is pointing here because there is some research evidence supporting doing this. For instance, the original GPTQ paper uses 8x more tokens than I do currently. But they are using larger token windows and double the sequences. This also is a very cheap implementation. 

From all this deliberation, I have decided to first use more calibration tokens. I will change the window from 64 to 128, essentially doubling the calibration data. At this point, I hope that it will nudge the perplexity lower to meet the requirement. Since I only need a 0.054 decrease, this is a plausible experiment to run. 

