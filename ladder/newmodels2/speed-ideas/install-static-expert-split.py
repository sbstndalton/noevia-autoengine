from pathlib import Path

def edit(name, replacements):
    p = Path(name)
    source = p.read_text()
    for old, new in replacements:
        assert source.count(old) == 1, (name, old, source.count(old))
        source = source.replace(old, new, 1)
    tmp = p.with_suffix(p.suffix + '.speed-new')
    tmp.write_text(source)
    tmp.replace(p)

edit('src/llama-hot-experts.h', [
    ('        ggml_tensor * cold_map = nullptr;', '        ggml_tensor * peer_map = nullptr; // second GPU map for fixed expert splits\n        ggml_tensor * cold_map = nullptr;'),
    ('get_experts(const ggml_tensor * w) const;', 'get_experts(const ggml_tensor * w, bool peer = false) const;'),
    ('std::unordered_map<const ggml_tensor *, ggml_tensor *> experts;', 'std::unordered_map<const ggml_tensor *, ggml_tensor *> experts;\n    std::unordered_map<const ggml_tensor *, ggml_tensor *> peer_experts;'),
])
edit('src/llama-hot-experts.cpp', [
    ('''ggml_tensor * llama_hot_experts::get_experts(const ggml_tensor * w) const {
    const auto it = experts.find(w);
    return it == experts.end() ? nullptr : it->second;''', '''ggml_tensor * llama_hot_experts::get_experts(const ggml_tensor * w, bool peer) const {
    const auto & copies = peer ? peer_experts : experts;
    const auto it = copies.find(w);
    return it == copies.end() ? nullptr : it->second;'''),
    ('} // namespace\n\nbool llama_hot_experts_enabled()', Path('/dev/stdin').read_text() + '\n} // namespace\n\nbool llama_hot_experts_enabled()'),
    ('''    return path != nullptr && *path != '\\0';''', '''    const char * split = getenv("AE_STATIC_EXPERT_SPLIT");
    return (path != nullptr && *path != '\\0') || (split != nullptr && strcmp(split, "1") == 0);'''),
    ('''        model.hot_experts = hot_create(model, backends, used, getenv("AE_HOT_EXPERTS"));''', '''        const char * split = getenv("AE_STATIC_EXPERT_SPLIT");
        if (split != nullptr && strcmp(split, "1") == 0) {
            model.hot_experts = split_create(model, backends, used);
        } else {
            model.hot_experts = hot_create(model, backends, used, getenv("AE_HOT_EXPERTS"));
        }'''),
])
edit('src/llama-graph.cpp', [
    ('(model.hot_experts->get_experts(w) == nullptr || (hdmd != nullptr', '''(model.hot_experts->get_experts(w) == nullptr ||
                     (hot->peer_map != nullptr && model.hot_experts->get_experts(w, true) == nullptr) ||
                     (hdmd != nullptr'''),
    ('''    // hot_pass: read the device copies of the hot experts (mm_ids are their slots)
    auto build_experts = [&](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, bool hot_pass = false) {
        auto build_lora_mm_id = [&](ggml_tensor * w, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * w_s, ggml_tensor * mm_ids, bool cached) {
            if (hot_pass) {
                return this->build_lora_mm_id(model.hot_experts->get_experts(w), cur, ids, w_s, mm_ids, false);''', '''    // device_copy is zero for the original weights, one for the first copy, and two for its peer.
    auto build_experts = [&](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, int device_copy = 0) {
        auto build_lora_mm_id = [&](ggml_tensor * w, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * w_s, ggml_tensor * mm_ids, bool cached) {
            if (device_copy != 0) {
                return this->build_lora_mm_id(model.hot_experts->get_experts(w, device_copy == 2), cur, ids, w_s, mm_ids, false);'''),
    ('''        ggml_tensor * cold_ids = ggml_get_rows(ctx0, hot->cold_map, ids);
        cold_ids = ggml_reshape_2d(ctx0, cold_ids, selected_experts->ne[0], selected_experts->ne[1]);
        cb(cold_ids, "ffn_moe_cold_ids", il);

        // the hot pass first, so that the device computes it while the host computes the cold one
        experts = build_experts(cur, selected_experts, hot_ids, false, true);
        cb(experts, "ffn_moe_down_hot", il);
        ggml_build_forward_expand(gf, experts);
        experts = ggml_add(ctx0, experts, build_experts(cur, selected_experts, cold_ids, false));''', '''        ggml_tensor * other_ids = ggml_get_rows(ctx0, hot->peer_map ? hot->peer_map : hot->cold_map, ids);
        other_ids = ggml_reshape_2d(ctx0, other_ids, selected_experts->ne[0], selected_experts->ne[1]);
        cb(other_ids, hot->peer_map ? "ffn_moe_peer_ids" : "ffn_moe_cold_ids", il);

        // Preserve the original route indices so the weighted expert outputs sum in the original order.
        experts = build_experts(cur, selected_experts, hot_ids, false, 1);
        cb(experts, "ffn_moe_down_hot", il);
        ggml_build_forward_expand(gf, experts);
        experts = ggml_add(ctx0, experts, build_experts(cur, selected_experts, other_ids, false, hot->peer_map ? 2 : 0));'''),
])
