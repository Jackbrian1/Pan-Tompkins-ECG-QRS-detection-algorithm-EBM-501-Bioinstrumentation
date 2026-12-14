# -*- coding: utf-8 -*-
"""
EBM 501  Biomedical Instrumentation II
Week 8 in-class activity  -  Pan-Tompkins in forty minutes

WHAT YOU HAVE TO DO
    Four blocks are marked TODO. Everything else works. Do not rewrite the
    parts that already work - if your score is bad, it is almost certainly
    one of the four blocks, and rewriting the loader will not help.

        TODO 1   differentiate()       stage 2
        TODO 2   square()              stage 3
        TODO 3   integrate()           stage 4
        TODO 4   the two constants at the top of detect()   stage 5

HOW TO RUN
    python3 pan_tompkins_template.py record_A.csv annotations_A.csv

    Add --plot fp.png to save a picture of your first false detection.
    That picture is part of what you hand in.

WHAT YOU HAND IN BEFORE YOU LEAVE
    1. Sensitivity and PPV for record_A
    2. The reconciled counts: TP, FP, FN, and both reconciliation checks
    3. One annotated false-detection plot

Your partner's record is not the same as yours. Comparing scores across
groups is the point of the last ten minutes, so write yours on the board.
"""
import argparse
import csv

import numpy as np
from scipy.signal import butter, filtfilt

FS = 500.0            # sampling rate, S/s. Both records.
MATCH_MS = 150.0      # a detection matches an annotation within this
REFRACTORY_MS = 200.0 # dead time after a detection (handout section 6)
INTEGRATION_MS = 150.0


# ===========================================================================
#  Given. These work. Leave them alone.
# ===========================================================================

def load_record(path):
    sig = []
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            sig.append(float(row[1]))
    return np.asarray(sig)


def load_annotations(path):
    samples, labels = [], []
    with open(path) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            samples.append(int(row[0]))
            labels.append(row[1])
    return np.asarray(samples), labels


def bandpass(sig, fs=FS, lo=5.0, hi=15.0, order=2):
    """Stage 1. The 5-15 Hz detection band.

    This is a detection filter, not a display filter. It destroys
    morphology on purpose, to maximise QRS energy against everything else
    (handout, self-check Q8). filtfilt makes it zero-phase - which also
    makes it non-causal. Remember that when Assignment 8 asks you for the
    latency of your detector.
    """
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)


def locate_r(banded, peaks, fs=FS, back_ms=40.0, fwd_ms=220.0):
    """Turn an integrator peak into an R-peak sample.

    The integration window spreads one QRS into a trapezoid with a flat
    top, and the threshold is crossed on its leading edge - roughly 80 ms
    before the R wave at this sampling rate. That is why this window looks
    forward rather than sitting symmetrically around the peak.

    It searches the band-passed signal, not the raw one: on several of
    these records a T wave or a lump of baseline wander would win an
    amplitude contest against the R wave in the raw signal.
    """
    b = int(back_ms * fs / 1000.0)
    f = int(fwd_ms * fs / 1000.0)
    out = []
    for p in peaks:
        lo, hi = max(0, p - b), min(len(banded), p + f)
        if hi > lo:
            out.append(lo + int(np.argmax(np.abs(banded[lo:hi]))))
    return np.asarray(sorted(set(out)), dtype=int)


def match(detections, annotations, fs=FS, tol_ms=MATCH_MS):
    """Match detections to annotations within +/- 150 ms.

    Each annotation can be matched at most once. A second detection
    inside the same window is a false positive, not a second true
    positive - which is exactly what refractory blanking is there to
    prevent.

    Returns (true_positive_pairs, false_positives, false_negatives).
    """
    tol = tol_ms * fs / 1000.0
    used = np.zeros(len(annotations), dtype=bool)
    tp_pairs, fp = [], []
    for d in detections:
        cand = np.where((np.abs(annotations - d) <= tol) & ~used)[0]
        if len(cand):
            k = cand[int(np.argmin(np.abs(annotations[cand] - d)))]
            used[k] = True
            tp_pairs.append((d, annotations[k]))
        else:
            fp.append(d)
    return tp_pairs, np.asarray(fp, dtype=int), annotations[~used]


# ===========================================================================
#  TODO 1 - stage 2, differentiate
# ===========================================================================

def differentiate(x, fs=FS):
    """Convert slope into amplitude.

    WHY. The QRS is distinguished from the P and T waves by its slope,
    not by its amplitude. A T wave can be taller than an R wave and still
    be far slower. Differentiating is what suppresses it.

    WHAT TO WRITE. Pan and Tompkins use the five-point derivative

        y[n] = (fs/8) * ( 2x[n] + x[n-1] - x[n-3] - 2x[n-4] )

    Write it as a convolution so it runs in one line over the whole array.
    np.convolve(x, kernel, mode="same") keeps the output aligned with the
    input; remember that convolution reverses the kernel.

    A plain np.diff is a cruder derivative and will also work, but it is
    noisier - try it afterwards and see what it costs you.
    """
    # Emphasizes steep changes in the signal, characteristic of QRS complexes
    # Convolution kernel follows the coefficients in the stated equation.
    kernel = np.array([2.0, 1.0, 0.0, -1.0, -2.0]) * (fs / 8.0)
    return np.convolve(x, kernel, mode="same")


# ===========================================================================
#  TODO 2 - stage 3, square
# ===========================================================================

def square(x):
    """Make everything positive and emphasise the large values.

    WHY. Two reasons. It rectifies, so upward and downward slopes both
    contribute. And it is non-linear, which means the pipeline as a whole
    cannot be collapsed into one equivalent filter - the point the
    handout makes in section 6.

    WHAT TO WRITE. One line.
    """
    return np.square(x)


# ===========================================================================
#  TODO 3 - stage 4, moving-window integration
# ===========================================================================

def integrate(x, fs=FS, ms=INTEGRATION_MS):
    """Smooth the squared derivative over a window matched to the QRS.

    WHY. The squared derivative of one QRS is several separate humps -
    the Q-R upslope, the R-S downslope. Integrating over about one QRS
    duration merges them into a single feature you can threshold.

    WHAT TO WRITE. A moving average of length ms milliseconds. Convert
    the window from milliseconds to samples first; at 500 S/s a 150 ms
    window is not 150 samples.

    THE TRADE. Too short and you get several humps per beat, so one beat
    is detected two or three times. Too long and adjacent beats merge
    into one, so you miss beats at high heart rates. Try 80 ms and
    250 ms afterwards and watch which error each one produces - that
    observation is worth more than the mark.
    """
    window_samples = max(1, int(round(ms * fs / 1000.0)))
    kernel = np.ones(window_samples, dtype=float) / window_samples
    return np.convolve(x, kernel, mode="same")


# ===========================================================================
#  TODO 4 - stage 5, the adaptive threshold
# ===========================================================================

def detect(integrated, fs=FS, refractory_ms=REFRACTORY_MS, search_back=True):
    """Adaptive double threshold with refractory blanking and search-back.

    The structure is written for you. Two constants are not, and they are
    what you tune.

    THRESHOLD_FRACTION  where the threshold sits between the running
                        noise estimate and the running signal estimate.
                        Pan and Tompkins use 0.25. Low values find more
                        beats and more noise; high values the reverse.

    REFRACTORY_MS       the dead time after a detection, passed in from
                        the top of this file. The handout says about
                        200 ms. No physiological beat follows another
                        inside that, so anything that does is the same
                        beat counted twice.

    Tune these two against your record and leave the rest alone. If you
    find yourself wanting to change the structure, read your false
    detections first - they will usually tell you it is one of the
    earlier stages that is wrong.
    """
    
    THRESHOLD_FRACTION = 0.60 #modified threshold

    n = len(integrated)
    refractory = int(refractory_ms * fs / 1000.0)

    init = integrated[: int(2 * fs)]
    spki = float(np.max(init)) * 0.25 if init.size else 0.0
    npki = float(np.mean(init)) * 0.5 if init.size else 0.0

    peaks, rr = [], []
    i, last, rr_mean = 1, -refractory, fs * 0.8

    while i < n - 1:
        if not (integrated[i] > integrated[i - 1]
                and integrated[i] >= integrated[i + 1]):
            i += 1
            continue

        peak = integrated[i]
        thr1 = npki + THRESHOLD_FRACTION * (spki - npki)

        if peak > thr1 and (i - last) > refractory:
            peaks.append(i)
            spki = 0.125 * peak + 0.875 * spki
            if last > 0:
                rr.append(i - last)
                if len(rr) > 8:
                    rr.pop(0)
                rr_mean = float(np.mean(rr))
            last = i
        else:
            npki = 0.125 * peak + 0.875 * npki
            # Search-back: nothing found in 1.66 x the running RR interval,
            # so go back over that stretch at half the threshold.
            if search_back and peaks and (i - last) > 1.66 * rr_mean:
                lo, hi = last + refractory, i
                if hi - lo > 2:
                    j = int(np.argmax(integrated[lo:hi])) + lo
                    if integrated[j] > 0.5 * thr1:
                        peaks.append(j)
                        spki = 0.25 * integrated[j] + 0.75 * spki
                        last = j
        i += 1

    return np.asarray(peaks, dtype=int)


# ===========================================================================
#  Scoring. Worked Example 2, in code.
# ===========================================================================

def report(detections, annotations, duration_s):
    tp_pairs, fp, fn = match(detections, annotations)
    tp, nfp, nfn = len(tp_pairs), len(fp), len(fn)

    se = 100.0 * tp / (tp + nfn) if (tp + nfn) else float("nan")
    ppv = 100.0 * tp / (tp + nfp) if (tp + nfp) else float("nan")
    fa_per_hour = nfp * 3600.0 / duration_s

    print(f"  annotations {len(annotations)}    detections {len(detections)}")
    print(f"  TP {tp}    FP {nfp}    FN {nfn}")
    ok1 = tp + nfn == len(annotations)
    ok2 = tp + nfp == len(detections)
    print(f"  reconcile  TP+FN = {tp + nfn} vs {len(annotations)} annotations"
          f"   {'OK' if ok1 else 'MISMATCH - your matching is wrong'}")
    print(f"             TP+FP = {tp + nfp} vs {len(detections)} detections"
          f"   {'OK' if ok2 else 'MISMATCH - your matching is wrong'}")
    print(f"  Se  {se:5.1f} %     PPV {ppv:5.1f} %")
    print(f"  false alarms {fa_per_hour:.0f} per hour "
          f"({fa_per_hour / 60.0:.1f} per minute)")
    #print("\n  Now say what that false-alarm rate would mean on a ward.")
    return tp_pairs, fp, fn


def plot_false_detection(raw, annotations, fp, path, fs=FS):
    """Save a picture of the first false detection with its context."""
    if not len(fp):
        print("  no false detections to plot - say so in your hand-in")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    k = int(fp[0])
    lo, hi = max(0, k - int(1.5 * fs)), min(len(raw), k + int(1.5 * fs))
    t = np.arange(lo, hi) / fs
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(t, raw[lo:hi], lw=0.9, color="#123C50")
    inwin = annotations[(annotations >= lo) & (annotations < hi)]
    if len(inwin):
        ax.plot(inwin / fs, raw[inwin], "o", ms=6, mfc="none",
                color="#0A9A59", label="annotated beat")
    ax.plot(k / fs, raw[k], "x", ms=11, mew=2, color="#B33A3A",
            label="false detection")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mV")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    #print(f"  wrote {path} - annotate it with WHY the detector fired here")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("annotations")
    ap.add_argument("--plot", help="save the first false detection here")
    a = ap.parse_args()

    raw = load_record(a.record)
    ann, labels = load_annotations(a.annotations)
    print(f"{a.record}   {len(raw)} samples, {len(raw) / FS:.0f} s")

    banded = bandpass(raw)
    x = differentiate(banded)      # TODO 1
    x = square(x)                  # TODO 2
    x = integrate(x)               # TODO 3
    peaks = detect(x)              # TODO 4
    det = locate_r(banded, peaks)

    tp_pairs, fp, fn = report(det, ann, len(raw) / FS)
    if a.plot:
        plot_false_detection(raw, ann, fp, a.plot)


if __name__ == "__main__":
    main()
