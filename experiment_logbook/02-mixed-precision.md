## mixed precision results

| Metric                  | Measured             | Candidate target       | Result |
| ----------------------- | -------------------- | ---------------------- | ------ |
| GPU-resident weights    | 373.23 MiB           | <= 384.00 MiB          | PASS   |
| Peak CUDA allocation    | 656.83 MiB           | -                      | -      |
| Perplexity              | 20.870 (1.158x FP16) | <= 18.919 (1.05x FP16) | FAIL   |
| p95 time to first token | 68.60 ms             | <= 300 ms              | PASS   |
| p95 decode time         | 48.84 ms/token       | <= 30 ms/token         | FAIL   |
| Completed requests      | 100 / 100            | 100 / 100              | PASS   |


As expected, the model memory is below the target but the perplexity increased too much and decode throughput is worse as well. As a result, a better quantization technique is needed to reduce the perplexity over RTN quantization. Therefore, what pops to mind is AWQ and/or GPTQ because I want to quantize with the focus of keeping perplexity below my target. Both these techniques incorporate awareness of the impact on quantization on activations by running a calibration dataset and collecting activation statistics, but they differ in how they decide to make corrections in the weights to compensate for the error quantization creates. Both will serve the purposes and to decide one over the other remains another question to probe. 

The algorithms:  

Essentially, GPTQ only cares on the final result of the activations, meaning it makes adjustments across the weights to ensure the output remains as close as possible. The objective it is trying to solve is L = ||XW - XW_hat||**2. To do this, it uses the Hessian of this objective function to find how changes in different weights interact based on the relationships of their corresponding activations (the off diagonal elements) and how sensitive the layer output is to changes in individual weights (the diagonal of the matrix). For instance, if two activation output channels are highly correlated, reducing one of the weights and increasing the other may likely lead to their output contributions to compensate each other, hence similar outputs. 

AWQ operates on the assumption that some input channels consistently produce much larger activations than others. Weights associated with these channels therefore are sensitive to changes, hence sensitive to quantization. So AWQ is basically trying to scale both the input activations (which remain fp16) and the weights (which will be quantized) such that the output error (the difference between original output and the quantized model output is minimized). The objective is to minimize the magnitude of L = ||Y - Y_hat||**2 where Y = (XS_inv)(SW) and Y_hat = (XS_inv)Q(SW)--Q denotes SW being quantized. 

One way I like to remember each of these is that AWQ scales both the weights and input activations while GPTQ only adjusts the weights. 

Also, a computationally important point is that AWQ utilizes A LOT less memory than GPTQ, largely because GPTQ requires computing the Hessian, which is a large matrix depending on the size of the hidden dimension (h_dim x h_dim elements). AWQ only requires a vector of size h_dim. However, this isn't that big of a deal because quantization happens offline, so the extra memory isn't really a worry. So for this situation with a strict memory requirement, these calculations aren't taken into account in the final analysis. 

So then which technique to use?  

After searching through some of the literature, there is some evidence that GPTQ is better for smaller models (https://mseyfi.github.io/llm-vlm/inference/lab-compare-rtn-gptq-awq-smoothquant-and.html, https://dmxsf.com/en/wiki/inference/quantization), but it isn't conclusive because this restrictive experimental environment is not the same as the evidence.  

Furthermore, one plausible hypothesis to support GPTQ over AWQ is that smaller models have less representational redundancy, i.e., have to compress more info in a smaller activation space, which makes them especially sensitive to errors introduced throughout their weights. AWQ protects important channels through scaling whereas GPTQ explicitly redistributes quantization errors across the remaining weights. This suggests that GPTQ might be better since it adjusts weights to make the output similar rather than picking scaling factors. So based on this rationale, I believe GPTQ is more favorable for my purposes.  

Therefore, I conclude that I will use GPTQ to quantize the model with the same precisions as before, and then I will run the benchmark again. I expect the perplexity to drop, but I am unsure whether it will surpass the threshold required. I also expect the decode throughput to remain about the same because it has the same reconstruction overhead as before. Lastly, I want to make note that once I surpass the threshold I will run the experiment three times to ensure the average remains below. 
