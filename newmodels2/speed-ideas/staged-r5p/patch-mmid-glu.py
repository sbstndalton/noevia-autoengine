import sys
p = sys.argv[1]
s = open(p).read()

anchor = "static int ggml_cpu_try_fuse_ops("
assert s.count(anchor) == 1
fused = r'''// GGML_CPU_MMID_GLU_FUSED (default 1): MUL_MAT_ID(a) + MUL_MAT_ID(b) + GLU(SWIGLU, a, b) with the same activation and
// ids run as one pass: the activation is quantized once, the rows are grouped once, both projections of an (expert, row
// chunk) task are computed back to back and SWIGLU is applied to that chunk right away (chunk starts are multiples of 16,
// so the SIMD/tail split of ggml_vec_swiglu_f32 matches the per-row op). Every value is computed by the same functions
// as the unfused nodes, so the outputs are bitwise equal; a and b are still written.
static int ggml_cpu_mmid_glu_fused_env = -1;

static bool ggml_cpu_mmid_glu_can_fuse(const struct ggml_cgraph * cgraph, int node_n) {
    if (node_n + 2 >= cgraph->n_nodes) {
        return false;
    }
    const struct ggml_tensor * a = cgraph->nodes[node_n];
    const struct ggml_tensor * b = cgraph->nodes[node_n + 1];
    const struct ggml_tensor * g = cgraph->nodes[node_n + 2];
    if (a->op != GGML_OP_MUL_MAT_ID || b->op != GGML_OP_MUL_MAT_ID || g->op != GGML_OP_GLU) {
        return false;
    }
    if (((a->flags & b->flags & g->flags) & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    if (ggml_get_glu_op(g) != GGML_GLU_OP_SWIGLU || g->src[1] == NULL) {
        return false;
    }
    if (!((g->src[0] == a && g->src[1] == b) || (g->src[0] == b && g->src[1] == a))) {
        return false;
    }
    if (a->src[1] != b->src[1] || a->src[2] != b->src[2]) {
        return false;
    }
    if (a->src[0]->type != b->src[0]->type || !ggml_are_same_shape(a->src[0], b->src[0]) || !ggml_are_same_shape(a, b)) {
        return false;
    }
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || a->src[1]->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(g) || !ggml_are_same_shape(a, g)) {
        return false;
    }
    const struct ggml_tensor * ids = a->src[2];
    if (ids->ne[1] > 8 || a->src[0]->ne[2] < 4 || ggml_is_numa()) {
        return false; // decode-size batches only (the flat path of MUL_MAT_ID)
    }
    if (a->src[0]->ne[1] % 16 != 0) {
        return false;
    }
    const enum ggml_type vdt = type_traits_cpu[a->src[0]->type].vec_dot_type;
    if (type_traits_cpu[vdt].from_float == NULL) {
        return false;
    }
    return true;
}

static void ggml_compute_forward_mmid_glu_fused(
        const struct ggml_compute_params * params,
        struct ggml_tensor * da,
        struct ggml_tensor * db,
        struct ggml_tensor * dg) {
    const struct ggml_tensor * src0a = da->src[0];
    const struct ggml_tensor * src0b = db->src[0];
    const struct ggml_tensor * src1  = da->src[1];
    const struct ggml_tensor * ids   = da->src[2];
    const struct ggml_tensor * gate  = dg->src[0];
    const struct ggml_tensor * up    = dg->src[1];

    const struct ggml_tensor * src0 = src0a;
    struct ggml_tensor * dst = da;
    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const enum ggml_type type = src0->type;
    const bool src1_cont = ggml_is_contiguous(src1);
    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float   = type_traits_cpu[vec_dot_type].from_float;

    const int n_ids = ids->ne[0];
    const int n_as  = ne02;

    void * wdata_cur = params->wdata;
    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }
    int64_t * matrix_row_counts = incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));
    struct mmid_row_mapping * matrix_rows =
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));
    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);
    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    // the activation, once for both projections (each row is quantized by the same from_float call as in MUL_MAT_ID)
    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;
        const int64_t n_rows = ne13*ne12*ne11;
        for (int64_t r = ith; r < n_rows; r += nth) {
            const int64_t i11 = r % ne11;
            const int64_t t   = r / ne11;
            const int64_t i12 = t % ne12;
            const int64_t i13 = t / ne12;
            from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                       (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1), ne10);
        }
    }

    if (ith == 0) {
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));
        int32_t * meta = (int32_t *) atomic_current_chunk[1];
        int32_t * active_experts = (int32_t *) atomic_current_chunk[2];
        int32_t n_active = 0;
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);
                assert(i02 == -1 || (i02 >= 0 && i02 < n_as));
                if (i02 == -1) {
                    memset((char *) da->data + id*nb1 + iid1*nb2, 0, ne0*sizeof(float));
                    memset((char *) db->data + id*nb1 + iid1*nb2, 0, ne0*sizeof(float));
                    // swiglu(0, 0) of the unfused GLU, computed by the same function
                    ggml_vec_swiglu_f32((int) ne0, (float *) ((char *) dg->data + id*dg->nb[1] + iid1*dg->nb[2]),
                        (const float *) ((const char *) gate->data + id*gate->nb[1] + iid1*gate->nb[2]),
                        (const float *) ((const char *) up->data   + id*up->nb[1]   + iid1*up->nb[2]));
                    continue;
                }
                if (matrix_row_counts[i02] == 0) {
                    active_experts[n_active++] = i02;
                }
                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }
        meta[0] = n_active;
        atomic_store_explicit((atomic_int *) atomic_current_chunk[0], 0, memory_order_relaxed);
    }
    ggml_barrier(params->threadpool);

    const int32_t * meta = (const int32_t *) atomic_current_chunk[1];
    const int32_t n_active = meta[0];
    if (n_active == 0) {
        return;
    }
    const int32_t * active_experts = (const int32_t *) atomic_current_chunk[2];
    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);
    const int64_t nr0 = ne01;
    int64_t chunk0 = 64;
    while (chunk0 > 16 && (int64_t) n_active * ((nr0 + chunk0 - 1) / chunk0) < (int64_t) nth * 4) {
        chunk0 >>= 1;
    }
    const int64_t nchunk0 = (nr0 + chunk0 - 1) / chunk0;
    const int64_t total_chunks = (int64_t) n_active * nchunk0;
    atomic_int * ctr = (atomic_int *) atomic_current_chunk[0];

    for (;;) {
        const int c = atomic_fetch_add_explicit(ctr, 1, memory_order_relaxed);
        if (c >= total_chunks) {
            break;
        }
        const int cur_a = active_experts[c / nchunk0];
        const int64_t ir0_start = (c % nchunk0) * chunk0;
        const int64_t ir0_end   = MIN(ir0_start + chunk0, nr0);
        const int64_t cne1 = matrix_row_counts[cur_a];
        ggml_compute_forward_mul_mat_id_one_chunk(da, src0a, src1, ids, cur_a, ir0_start, ir0_end, 0, cne1,
            (const char *) src0a->data + (size_t) cur_a * nb02, matrix_rows, row_size, src1_cont, wdata);
        ggml_compute_forward_mul_mat_id_one_chunk(db, src0b, src1, ids, cur_a, ir0_start, ir0_end, 0, cne1,
            (const char *) src0b->data + (size_t) cur_a * src0b->nb[2], matrix_rows, row_size, src1_cont, wdata);
        for (int64_t r = 0; r < cne1; ++r) {
            const struct mmid_row_mapping m = MMID_MATRIX_ROW(cur_a, r);
            const size_t og = m.i1*dg->nb[1]   + m.i2*dg->nb[2];
            const size_t o0 = m.i1*gate->nb[1] + m.i2*gate->nb[2];
            const size_t o1 = m.i1*up->nb[1]   + m.i2*up->nb[2];
            ggml_vec_swiglu_f32((int) (ir0_end - ir0_start),
                (float *) ((char *) dg->data + og) + ir0_start,
                (const float *) ((const char *) gate->data + o0) + ir0_start,
                (const float *) ((const char *) up->data   + o1) + ir0_start);
        }
    }
}

'''
s = s.replace(anchor, fused + anchor)

a = '''    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_RMS_NORM) {'''
b = '''    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_MUL_MAT_ID) {
        if (ggml_cpu_mmid_glu_fused_env < 0) {
            const char * v = getenv("GGML_CPU_MMID_GLU_FUSED");
            ggml_cpu_mmid_glu_fused_env = (v == NULL) ? 1 : (atoi(v) != 0 ? 1 : 0);
        }
        if (ggml_cpu_mmid_glu_fused_env && ggml_cpu_mmid_glu_can_fuse(cgraph, node_n)) {
            static atomic_int logged = 0;
            if (params->ith == 0 && atomic_exchange(&logged, 1) == 0) {
                GGML_LOG_INFO("[cpu-mmid-glu-fused] MUL_MAT_ID x2 + SWIGLU fused (%s)\n", ggml_type_name(cgraph->nodes[node_n]->src[0]->type));
            }
            ggml_compute_forward_mmid_glu_fused(params, cgraph->nodes[node_n], cgraph->nodes[node_n + 1], cgraph->nodes[node_n + 2]);
            return 2;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {'''
assert s.count(a) == 1; s = s.replace(a, b)
open(p + ".new", "w").write(s)
print("ok")
