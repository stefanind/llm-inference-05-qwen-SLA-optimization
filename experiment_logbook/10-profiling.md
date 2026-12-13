## fp16 vs gptq profile 

| Measurement                             | FP16 (ms/token) | GPTQ cal128 (ms/token) | GPTQ - FP16 |
| --------------------------------------- | --------------: | --------------------: | ----------: |
| Unprofiled decode sample                |          24.237 |                55.337 |     +31.100 |
| GPU activity in trace                   |           8.352 |                43.753 |     +35.400 |
| GPU gaps between activities in trace    |          38.380 |                34.049 |      -4.331 |
| Token embedding                         |           0.006 |                 0.031 |      +0.024 |
| Attention and KV cache                  |          21.464 |                19.428 |      -2.036 |
| MLP total                               |           8.561 |                59.661 |     +51.100 |
| MLP weight unpacking and dequantization |           0.000 |                30.385 |     +30.385 |
| MLP matrix multiplies                   |           2.979 |                 3.228 |      +0.249 |
| Output head total                       |           2.669 |                 7.925 |      +5.255 |
| Output head weight dequantization       |           0.000 |                 5.235 |      +5.235 |
| Output head matrix multiply             |           1.335 |                 1.345 |      +0.010 |
| Token selection                         |           0.028 |                 0.024 |      -0.005 |  

The profiling results are quite striking. The glaring figure is the MLP weight unpacking and dequantization ms/token, as was expected. And when you take a look at the profile, it clearly supports this. (top is fp16 baseline and bottom is gptq).

![GPTQ vs baseline profiling results](images/fp16-vs-gptq-profile-trace.png)  

--------------------------------------

In the image above, the corresponding functions that account for 'decode.weight_prep' are `unpack_int4` and `dequantize_groups`. These functions are called three times, once for each gate_proj, up_proj, and down_proj of the MLP. When scrolling in to see the CPU calls, it is clear (image below).  

![CPU launches of weight prep](images/gptq-decode-weight-prep-cpu.png)  

```python
def unpack_int4(packed):
    low = packed & 0x0F
    high = packed >> 4
    nibbles = torch.stack((low, high), dim=-1)
    return (nibbles ^ 8).to(torch.int8).sub_(8).flatten(-2)
```

When you compare the trace to the code in the function, they align perfectly, e.g., 
- the first bunch of aten calls are associated with 'packed & 0x0F'
- the second bunch are associated with 'packed >> 4'
- the third are 'torch.stack(...)'
- the fourth are 'nibbles ^ 8'
- fifth are '.to(torch.int8)'
- the next are '.sub_(8)'
- and lastly, the aten::flatten -> '.flatten(-2)' 

Note that this is only for the first weight prep step. There is a second that is directly associated with the `dequantize_groups` function. For brevity, I won't show the direct comparison again. You get the point. 

Therefore, from the evidence of the trace, it is quite clear to me that optimizing this is the next step since it bears the most fruit. But how to know exactly what to optimize? All this profile shows is that there is all this extra time associated with these two functions being applied on three weight matrices. So where is that time coming from?  





