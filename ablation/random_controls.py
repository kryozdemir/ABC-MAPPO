from fresh_training import require

def say(*args): print(*args)

def controls():
    import numpy as np
    from scheduler import Colony
    import abc_tw_v2_final as tw

    class UniformOnlooker:
        def choose_source(self):
            return int(self.rng.integers(4))

    class RandomT(UniformOnlooker, Colony):
        def __init__(self, method, n, seed, samples=8, limit=5):
            require(method == 'random_t', 'Unexpected random-T method')

            super().__init__('abc_t', n, seed, samples, limit)

        def mutate(self, i):
            old, k = self.sources[i]
            for _ in range(100):
                t = float(np.exp(self.rng.uniform(np.log(.5), np.log(2.))))
                if abs(t - old) >= .015:
                    return t, k
            return (.5 if old > 1.25 else 2.), k

    class RandomTW(UniformOnlooker, tw.TemporalColony):
        def mutate(self, i):
            old = self.sources[i]
            d = int(self.rng.integers(3))
            v = list(old)
            if d == 0:
                v[0] = 1 - v[0]
            else:
                low, high = (0, 24) if d == 1 else (4, 12)

                x = int(self.rng.integers(low, high))
                v[d] = x + int(x >= old[d])
            return tuple(v)

    return RandomT, RandomTW

def operator_test():
    import numpy as np
    import abc_tw_v2_final as tw
    RandomT, RandomTW = controls()
    for n in (5, 10):
        for kind in ('random_t', 'random_tw'):
            s = (RandomT(kind, n, 923, samples=2, limit=1) if kind == 'random_t'
                 else RandomTW(tw.METHOD, n, 923, samples=2, limit=1))
            expected = (1., n) if kind == 'random_t' else tw.ANCHOR
            initial = list(s.sources)
            require(initial[1] == expected, 'Anchor initialization')
            for i in (0, 2, 3):
                for _ in range(100):
                    v = s.mutate(i)
                    require(v != s.sources[i], 'No-op proposal')
                    if kind == 'random_t':
                        require(.5 <= v[0] <= 2.000001 and v[1] == n, 'T bounds')
                    else:
                        require(v[0] in (0, 1) and 0 <= v[1] <= 24 and 4 <= v[2] <= 12, 'TW bounds')
                        require(sum(a != b for a, b in zip(v, s.sources[i])) == 1, 'TW coordinate count')

            import copy
            r = copy.deepcopy(s.rng.bit_generator.state)
            s.fit = [0., 1., 100., 1000.]
            a = [s.choose_source() for _ in range(100)]
            s.rng.bit_generator.state = r
            s.fit = [1000., 100., 1., 0.]
            b = [s.choose_source() for _ in range(100)]
            require(a == b and set(a) == set(range(4)), 'Nonuniform/fitness dependent choice')
            s.fit = [None] * 4
            seen = set()
            rng = np.random.default_rng(71)
            for _ in range(1200):
                c = s.start()
                seen.add(c['phase'])
                if kind == 'random_t':
                    require(c['k'] == n and .5 <= c['t'] <= 2.000001, 'T action bounds')
                else:
                    require(c['k'] == (0 if c['i'] == 1 else n*2//5), 'TW mask count')
                    avail = np.ones((n, n+6), dtype=bool)
                    s.step_temperature(c, 0, avail)
                    require(np.all(np.isin(c['temps'], [np.float32(.7), np.float32(1.)])), 'TW temperature')
                s.observe(c, float(rng.normal(10, 2)))
                require(s.sources[1] == expected, 'Anchor drift')
            require(seen == {'warmup', 'employed', 'onlooker', 'scout'}, 'Missing phase')
            require(sum(s.counts) == 1200, 'Episode accounting')
    say('PASS_RANDOM_OPERATORS')
