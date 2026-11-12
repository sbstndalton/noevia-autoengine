# autoengine image: our combo llama.cpp tree (engine/llama, MIT) with ported PRs; runtime = the combo image.
FROM llama-sycl:459ab1cd-combo-b50
COPY bin/ /app/
