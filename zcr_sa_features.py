def _peak_normalize(X):
    """
    Scale shocks to |1|
    hoping to use feature on other stuff, including unnormalized
    X: (N, L) shocks, samples
    """
    X = np.asarray(X, dtype = np.float64)
    peak = np.abs(X).max(axis = 1, keepdims = True)
    return X / np.where(peak == 0, 1.0, peak) #to avoid dividing by 0

def estimate_noise_sigma(X, win = 64, q = 10):
    """
    noise level estimate function
    goal: cut the shock into windows (win = samples per window) and compute RMS
    (another option could be average absval) to find typical size and taking (q = 10) 
    10th lowest window
    """
    N, L = X.shape
    #num windows equal to sample size over samples per window
    #number of desired windows influences win, 
    #number of windows influences q(for finding optimal noise level to ignore)
    n_win = L // win 
    #drop odd samples, reshape to (N, windows, win)
    W = X[:, : n_win * win].reshape(N, n_win, win)
    rms = np.sqrt((W ** 2).mean(axis = 2)) #rms of each window
    return np.percentile(rms, q, axis = 1) # "qth" lowest rms score of the shock's(X's) windows

def _hold_last_state(s):
    """
    s is (N, L) of (-1, 0, +1), 0 being within dead band(returned rms)
    next stuff is hard to understand, so i pasted explanation

    Replace each 0 with the most recent nonzero value, so the signal "remembers"
    which side it was last on. Leading zeros (before the first nonzero) stay 0.

    Trick: for each position, find the index of the last nonzero entry so far
    (np.maximum.accumulate), then look the value up at that index.
    """
    # where s is nonzero keep index, else 0 
    idx = np.where(s != 0, np.arange(s.shape[1]), 0)
    # running maximum = idx of last nonzero so far
    idx = np.maximum.accumulate(idx, axis = 1)
    #fetch remembered values
    return np.take_along_axis(s, idx, axis = 1)

def zcr_features(X, fs, k_sigma = 5.0, win = 64, q =10, h_max = 0.5):
    """ 
    compute a noise-ignoring zero-cross-rate feature per shock
    fs: SAMPLE_RATE
    k_sigma: dead band half-width in noise levels, larger = stricter, turnabke knob , optimize?

    h_max : maximum ignorance level: h = 0.5, up to 50% of the maximum peak can be ignored,
    which prevents a full-window wave from inflating the noise rating - turnable knob

    returns dict of N length arrays:
        n_cross : number of clear sign changes
        zcr_hz  : dominant frequency estimate in Hz
        active_frac : fraction of the window between the first and last clear sign changes
    """
    X = _peak_normalize(X) #in case its not normalized

    # 1: dead band half-width per shock, (N, 1)  - 1e-12 prevents 0-width band
    h = h = np.minimum(k_sigma * estimate_noise_sigma(X, win, q), h_max)[:, None] + 1e-12

    # 2: label each sample (-1,0,1)
    s = np.where(X > h, 1, np.where(X < -h, -1, 0)).astype(np.int8)

    # 3: let band samples inherit last sign, then flip count
    state = _hold_last_state(s)
    #adjacent samples multiply to -1 when sign flips
    # A 0 -> +/-1 change at start becomes 0, so not counted
    n_cross = (state[:, 1:] * state[:, :-1] == -1).sum(axis = 1)

    # 4: active region between first and last significant sample
    above = np.abs(X) > h #boolean above (N, L)
    any_above = above.any(axis = 1) #correct noise value?
    first = np.argmax(above, axis = 1) #first true
    last = X.shape[1] - 1 - np.argmax(above[:, :: -1], axis = 1) #last true
    span = np.where(any_above, last - first + 1, 1) #active regions length in samples

    # 5: convert of Hz
    zcr_hz = 0.5 * n_cross * fs / span

    return {
        "n_cross" : n_cross,
        "zcr_hz" : zcr_hz,
        "active_frac" : any_above * span / X.shape[1],
    }
# how to measure? A large/largest one-sample step can easily just be a wave, how to measure abruptness?
# possible solution: Compare the biggest step/(uniquely abrupt step) to a high percentile - 
#  - step inside the same shock  -  crux - how to quantify high percentile step level when ignorant? optimise?

def abruptness_features(X, p = 99):
    """  
    X : (N,L)
    p : turnable, identifies what percent of the step sizes count as a "high percentile step"

    returns dict of N length arrays:
        jump_frac: biggest one-sample step in normalized shock
        log_spike_ratio : ratio of the biggest one-sample step to the p-th percentile step
                        log10(bs/pps) - <0.3 is smooth, >1 is abrupt
    """
    X = _peak_normalize(X)
    # ignore direction, take size of each one-sample change
    a = np.abs(np.diff(X, axis = 1))
    #biggest step per shock
    j_max = a.max(axis = 1)
    ref = np.percentile(a, p, axis = 1)
    return {
        "jump_frac" : j_max, #normalizing counts as dividing by peak
        "log_spike_ratio": np.log10(j_max / (ref + 1e-12)) #doesnt divide by zero if shock is flat
    }