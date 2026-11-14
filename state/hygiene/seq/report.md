# r2-hygiene seq seq: 27B (hyg arm) -> Flash-Next (hyg 1, no prewarm)

- hyg0.r1: 27B load_s 21.0 err None greedy identical to first run 3/3 tg [25.30511481242571, 26.719351021996875, 32.772458256963134] | FN cpu_experts resident 0.9638 -> 0.0371 | FN no-prewarm tg 13.27250004209907 @4K 14.730149916098878 majflt 222959 noisy True err None | load 6.31396484375
    27B log: 
- hyg1.r1: 27B load_s 18.0 err None greedy identical to first run 3/3 tg [24.925090591241684, 25.846645831201574, 32.03673177437539] | FN cpu_experts resident 0.9639 -> 0.9639 | FN no-prewarm tg 17.461411057360724 @4K 12.36466946587953 majflt 32433 noisy True err None | load 14.1201171875
    27B log: 
- hyg0.r2: 27B load_s 33.1 err None greedy identical to first run 3/3 tg [24.34280616247427, 25.635803032750616, 31.921744623919054] | FN cpu_experts resident 0.9638 -> 0.0 | FN no-prewarm tg 16.632689538182753 @4K 19.28315633748088 majflt 221491 noisy False err None | load 13.51220703125
    27B log: 
- hyg1.r2: 27B load_s 21.0 err None greedy identical to first run 3/3 tg [24.41467022588921, 25.921138866287507, 32.14751570163935] | FN cpu_experts resident 0.9639 -> 0.7338 | FN no-prewarm tg 14.904085081864592 @4K 16.020006175743084 majflt 88917 noisy False err None | load 14.25830078125
    27B log: 
