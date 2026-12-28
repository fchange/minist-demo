// 154-byte MNIST classifier, ported to dependency-free JavaScript.
//
// Original (Miles Cranmer, 2026-12-27, found with Astra + PySR):
// https://x.com/MilesCranmer/status/2137236204248764563
//
//   from numpy import*
//   d=gradient
//   p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
//
// Input contract: X is a prepared, centered 28x28 ink array (raw
// intensities, e.g. 0..255; any positive rescaling gives the same answer
// because the feature map is homogeneous of degree 2). The prediction is
// the digit with the LOWEST score. Verified against the NumPy original on
// the full MNIST test set: 9511/10000 = 95.11% (see verify_tiny154.mjs).
//
// How it works:
//   1. d(X)        -> two gradient maps (down, right)
//   2. d(d(X))     -> six maps: gradient of the 2-map stack along the stack
//                     axis and along each spatial axis
//   3. X * d(d(X)) -> "gated derivatives": ink masks its own derivatives
//   4. irfftn(...).T[:,:3].flat[:57]
//                  -> 57 low-frequency Fourier features of those six maps
//   5. weights     -> the 57 key bytes b give a 10x57 matrix b**(11..20),
//                     computed in signed int64 with overflow wraparound.
//                     The overflow is part of the model, not a bug: with
//                     exact (float) powers the accuracy collapses.
(function (global) {
    'use strict';

    var KEY = '+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P';
    var PROGRAM = [
        'from numpy import*',
        'd=gradient',
        'p=argmin([*b"' + KEY + '"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])'
    ].join('\n');

    var N = 28;

    // numpy.gradient with edge_order=1 along one axis of a 28x28 map.
    // axis 0 = down (rows), axis 1 = right (columns).
    function gradientAxis(map, axis) {
        var out = new Float64Array(N * N);
        for (var y = 0; y < N; y++) {
            for (var x = 0; x < N; x++) {
                var i = y * N + x;
                if (axis === 0) {
                    if (y === 0) out[i] = map[i + N] - map[i];
                    else if (y === N - 1) out[i] = map[i] - map[i - N];
                    else out[i] = (map[i + N] - map[i - N]) / 2;
                } else {
                    if (x === 0) out[i] = map[i + 1] - map[i];
                    else if (x === N - 1) out[i] = map[i] - map[i - 1];
                    else out[i] = (map[i + 1] - map[i - 1]) / 2;
                }
            }
        }
        return out;
    }

    // The six gated-derivative maps A[i][j] = X * d(d(X))[i][j],
    // i = 0..2 (stack / down / right derivative), j = 0..1 (which of the
    // two first-gradient maps). Returned as 6 flat 28x28 arrays, i-major.
    // Note A[0][0] === A[0][1]: with only two maps in the stack, the stack
    // derivative is the same difference at both ends.
    function gatedDerivativeMaps(x) {
        var g = [gradientAxis(x, 0), gradientAxis(x, 1)]; // dy, dx
        var second = [
            [null, null], // filled below: X * (dx - dy) for both j
            [gradientAxis(g[0], 0), gradientAxis(g[1], 0)],
            [gradientAxis(g[0], 1), gradientAxis(g[1], 1)]
        ];
        var stackDiff = new Float64Array(N * N);
        for (var i = 0; i < N * N; i++) stackDiff[i] = g[1][i] - g[0][i];
        second[0][0] = stackDiff;
        second[0][1] = stackDiff;

        var maps = [];
        for (var a = 0; a < 3; a++) {
            for (var b = 0; b < 2; b++) {
                var m = new Float64Array(N * N);
                for (var p = 0; p < N * N; p++) m[p] = x[p] * second[a][b][p];
                maps.push(m);
            }
        }
        return maps;
    }

    // 57 features: irfftn(A).T[:,:3].flat[:57] where A has shape (3,2,28,28).
    //
    // numpy's irfftn = inverse FFT over axes 0,1,2 (sizes 3,2,28), then
    // inverse real FFT over the last axis (28 -> 54). Transposing and
    // flattening means the first 57 entries are, in order:
    //   l = 0..3 (last-axis frequency), k = 0..2 (row frequency, only
    //   k = 0 for l = 3), j = 0..1, i = 0..2  (i fastest)
    // so only k < 3 and l < 4 are ever needed. We evaluate those DFT sums
    // directly instead of transforming the full 3x2x28x54 array.
    function features57(maps) {
        // C[i][j][k][m]: inverse DFT of A over (i, j, row), k = 0..2 only.
        // Stored flat as ((i*2 + j)*3 + k)*28 + m, complex as [re, im] pairs
        // in two parallel arrays.
        var cRe = new Float64Array(3 * 2 * 3 * N);
        var cIm = new Float64Array(3 * 2 * 3 * N);
        for (var i = 0; i < 3; i++) {
            for (var j = 0; j < 2; j++) {
                for (var k = 0; k < 3; k++) {
                    for (var m = 0; m < N; m++) {
                        var re = 0, im = 0;
                        for (var ip = 0; ip < 3; ip++) {
                            for (var jp = 0; jp < 2; jp++) {
                                var map = maps[ip * 2 + jp];
                                var baseAngle = 2 * Math.PI * (i * ip / 3 + j * jp / 2);
                                for (var r = 0; r < N; r++) {
                                    var v = map[r * N + m];
                                    if (v === 0) continue;
                                    var ang = baseAngle + 2 * Math.PI * k * r / N;
                                    re += v * Math.cos(ang);
                                    im += v * Math.sin(ang);
                                }
                            }
                        }
                        var idx = ((i * 2 + j) * 3 + k) * N + m;
                        cRe[idx] = re / (3 * 2 * N); // ifft normalization
                        cIm[idx] = im / (3 * 2 * N);
                    }
                }
            }
        }

        // Inverse real FFT of each length-28 sequence C[i][j][k][:] to
        // length 54, keeping l = 0..3:
        //   B[l] = (C[0] + (-1)^l C[27]
        //           + 2 * sum_{m=1..26} Re(C[m] * exp(2*pi*i*m*l/54))) / 54
        function irfftAt(i, j, k, l) {
            var base = ((i * 2 + j) * 3 + k) * N;
            var sum = cRe[base] + (l % 2 === 0 ? cRe[base + 27] : -cRe[base + 27]);
            for (var m = 1; m <= 26; m++) {
                var ang = 2 * Math.PI * m * l / 54;
                sum += 2 * (cRe[base + m] * Math.cos(ang) - cIm[base + m] * Math.sin(ang));
            }
            return sum / 54;
        }

        var feats = [];
        for (var l = 0; l < 4 && feats.length < 57; l++) {
            for (var k2 = 0; k2 < 3 && feats.length < 57; k2++) {
                for (var j2 = 0; j2 < 2 && feats.length < 57; j2++) {
                    for (var i2 = 0; i2 < 3 && feats.length < 57; i2++) {
                        feats.push(irfftAt(i2, j2, k2, l));
                    }
                }
            }
        }
        return feats;
    }

    // 10x57 weights: key byte b -> b**(11+digit) in signed int64 with
    // wraparound (BigInt.asIntN), rescaled by 2^-63 into [-1, 1).
    // Rescaling every weight by the same positive constant does not change
    // the argmin; it just keeps scores in a readable range.
    var WEIGHTS = (function () {
        var rows = [];
        for (var digit = 0; digit < 10; digit++) {
            var row = [];
            for (var t = 0; t < KEY.length; t++) {
                var w = BigInt.asIntN(64, BigInt(KEY.charCodeAt(t)) ** BigInt(11 + digit));
                row.push(Number(w) / 9223372036854775808); // 2^63
            }
            rows.push(row);
        }
        return rows;
    })();

    // x: array-like of 784 raw ink intensities (row-major 28x28).
    // Returns { prediction, scores[10], margin, features[57], maps[6] }.
    // Lower score = better match; margin = second-best minus best score.
    function predict(x) {
        if (!x || x.length !== N * N) {
            throw new Error('Tiny154.predict expects 784 pixels (28x28)');
        }
        var maps = gatedDerivativeMaps(x);
        var feats = features57(maps);
        var scores = WEIGHTS.map(function (row) {
            var s = 0;
            for (var t = 0; t < 57; t++) s += row[t] * feats[t];
            return s;
        });
        var best = 0;
        for (var d = 1; d < 10; d++) if (scores[d] < scores[best]) best = d;
        var second = Infinity;
        for (var d2 = 0; d2 < 10; d2++) {
            if (d2 !== best && scores[d2] < second) second = scores[d2];
        }
        return {
            prediction: best,
            scores: scores,
            margin: second - scores[best],
            features: feats,
            maps: maps
        };
    }

    var api = {
        KEY: KEY,
        PROGRAM: PROGRAM,
        WEIGHTS: WEIGHTS,
        predict: predict,
        gatedDerivativeMaps: gatedDerivativeMaps,
        features57: features57
    };

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = api;
    }
    global.Tiny154 = api;
})(typeof window !== 'undefined' ? window : globalThis);
