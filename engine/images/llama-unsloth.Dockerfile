# autoengine image: Unsloth llama.cpp fork master (MIT) built for SYCL bmg_g21; runtime = the combo image.
FROM llama-sycl:459ab1cd-combo-b50
COPY bin/ /app/
