# autoengine image: InferSSD (Apache-2.0) + our SYCL VRAM expert tier. Base = the stock InferSSD SYCL image (oneAPI runtime).
FROM inferssd-sycl:03b8d20a-b50
COPY bin/ /app/
