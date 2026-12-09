## gptq results

| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 373.23 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation    | 676.18 MiB           | -                      | -      |
| Perplexity              | 19.205 (1.066x FP16) | <= 18.919 (1.05x FP16) | FAIL   |
| p95 time to first token | 70.45 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 49.39 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |

Perplexity almost made it (0.016x off). Therefore, some further adjustments are needed to the quantization so that we can squeeze out some more performance. Then, since the result is getting closer, I will run the new changes three times with different seeds and conclude with the average. Also, everything else is as expected and I am happy the decode throughput did not change drastically.  

The idea here is to now adjust group sizes to be smaller for the weight tensors. This can be done because there is some room left to meet the memory target (10.77 MiB). From this, I know I can't reduce the group size for ALL weight tensors, so I will choose only the MLP or tied embedding weights. 

My first thought is to focus on the MLP because it is in INT4 so it would benefit more from a smaller group size to retain more of its precision. 

MLP numbers:  
| Group size | Number of scales | Scale memory | Total weight memory | Remaining budget | Result |
| ---------- | ---------------- | ------------ | ------------------- | ---------------- | ------ |
| 16         | 19,611,648       | 37.41 MiB    | 401.29 MiB          | -17.29 MiB       | FAIL   |
| 32         | 9,805,824        | 18.70 MiB    | 382.58 MiB          | 1.42 MiB         | PASS   |
| 64         | 4,902,912        | 9.35 MiB     | 373.23 MiB          | 10.77 MiB        | PASS   |  

From these numbers, it is clear that I can reduce the group size to 32 and meet the memory budget. 

The question remains though, why does group size matter this much such that I can rely on it to reduce perplexity? The most intuitive point to consider is the outlier effect, which means that choosing the scaling factor for quantization can be heavily impacted by an outlier shifting the factor. The other point is the natural distribution of the weights. For instance, suppose we take a group size of 64 where one group of 32 has a range of values from -1 to 1 and the other group of 32 has a range of -0.25 to 0.25. We also take a scale for all 64, and two scales, one for each group of 32. The scale of the group of 64 (at INT4) would have a step size of 1/7. When we apply this to a weight of 0.10, it rounds to 0.143.  

Here are the steps:  

I use a symmetric INT4 quantizer which uses integer codes from -7 to 7. 
(1) For each group, it computes a scale s, rounds a weight w to an integer code q, then reconstructs the weight as w_hat. 
(2) Here s equals to the max absolute weight value of the group divided by 7 for the integer code range (not -7 because absolute weight value is used). 
(3) q is equal to the round(w / s) and then w_hat is the product of q and s.  
(4) therefore, for group 64, s = 1/7 ; q = 1 ; w_hat ~= 0.142857 ; w - w_hat ~= 0.042857 (the error)
(5) and if we now calculate as if we had the two groups we'd also use the 0.25 ranges as their own group size, giving us s = 0.25/7 ; q = 3 ; w_hat ~= 0.107143 ; w - w_hat ~= 0.007143  

The intuition to ultimately digest is by giving smaller group sizes we retain more information to better reconstruct the weights after quantization, meaning more precise weights to compute with. Hence, being able to use a group size of 32 on the MLP weights would lead to a lower perplexity score. This is now what I will apply and then run the experiments. 


