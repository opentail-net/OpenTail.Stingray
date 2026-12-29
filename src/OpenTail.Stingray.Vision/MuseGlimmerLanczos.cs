// Copyright (c) Zhongkai Fu. All rights reserved.
// https://github.com/zhongkaifu/TensorSharp
//
// This file is part of TensorSharp.
//
// TensorSharp is licensed under the BSD-3-Clause license found in the LICENSE file in the root directory of this source tree.
//
// TensorSharp is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the BSD-3-Clause License for more details.
using System;
using System.Threading.Tasks;

namespace OpenTail.Stingray.Vision;

/// <summary>TensorSharp's Pillow-compatible Lanczos-3 resize, with horizontal then vertical u8 passes.</summary>
internal static class MuseGlimmerLanczos
{
        private const int PrecisionBits = 32 - 8 - 2;   // 22
        private const double FilterSupport = 3.0;        // Lanczos-3

        private static double Sinc(double v)
        {
            if (v == 0.0)
                return 1.0;
            double piV = v * 3.141592653589793238462643383279502884;
            return Math.Sin(piV) / piV;
        }

        private static double Lanczos3(double x)
        {
            if (-3.0 <= x && x < 3.0)
                return Sinc(x) * Sinc(x / 3.0);
            return 0.0;
        }

        /// <summary>
        /// Precompute the filter coefficients for one dimension. Returns the kernel
        /// size; bounds[xx*2+0] is the first contributing input index and
        /// bounds[xx*2+1] the contributing count for output pixel xx.
        /// </summary>
        private static int PrecomputeWeights(int inSize, int outSize, out int[] bounds, out int[] weights)
        {
            if (inSize <= 0 || outSize <= 0)
                throw new ArgumentException("PrecomputeWeights requires positive sizes");

            double scale = (double)inSize / outSize;
            double filterScale = scale;
            if (filterScale < 1.0)
                filterScale = 1.0;

            double support = FilterSupport * filterScale;
            int ksize = (int)Math.Ceiling(support) * 2 + 1;

            double[] pre = new double[(long)outSize * ksize];
            bounds = new int[outSize * 2];

            for (int xx = 0; xx < outSize; xx++)
            {
                double center = (xx + 0.5) * scale;
                double ww = 0.0;
                double ss = 1.0 / filterScale;

                int xmin = (int)(center - support + 0.5);
                if (xmin < 0)
                    xmin = 0;

                int xmax = (int)(center + support + 0.5);
                if (xmax > inSize)
                    xmax = inSize;

                xmax -= xmin;

                int x;
                for (x = 0; x < xmax; x++)
                {
                    double t = (x + xmin - center + 0.5) * ss;
                    double w = Lanczos3(t);
                    pre[(long)xx * ksize + x] = w;
                    ww += w;
                }

                for (x = 0; x < xmax; x++)
                {
                    if (ww != 0.0)
                        pre[(long)xx * ksize + x] /= ww;
                }

                for (; x < ksize; x++)
                    pre[(long)xx * ksize + x] = 0;

                bounds[xx * 2 + 0] = xmin;
                bounds[xx * 2 + 1] = xmax;
            }

            weights = new int[(long)outSize * ksize];
            double fxpScale = Math.ScaleB(1.0, PrecisionBits);
            for (long i = 0; i < (long)outSize * ksize; i++)
            {
                // Pillow adds +/- 0.5 then truncates toward zero (a plain round
                // would round twice).
                double rounded = pre[i] * fxpScale + (pre[i] < 0 ? -0.5 : 0.5);
                weights[i] = (int)rounded;
            }

            return ksize;
        }

        private static byte Clip8(int value)
        {
            if (value < 0) return 0;
            if (value > 255) return 255;
            return (byte)value;
        }

        private static byte[] ResampleHorizontal(byte[] src, int srcW, int srcH, int outW,
            int ksize, int[] bounds, int[] weights)
        {
            byte[] dst = new byte[(long)outW * srcH * 3];
            Parallel.For(0, srcH, yy =>
            {
                long srcRow = (long)yy * srcW * 3;
                long dstRow = (long)yy * outW * 3;
                for (int xx = 0; xx < outW; xx++)
                {
                    int xmin = bounds[xx * 2 + 0];
                    int xcnt = bounds[xx * 2 + 1];

                    int ss0 = 1 << (PrecisionBits - 1);
                    int ss1 = 1 << (PrecisionBits - 1);
                    int ss2 = 1 << (PrecisionBits - 1);

                    long wBase = (long)xx * ksize;
                    for (int x = 0; x < xcnt; x++)
                    {
                        long p = srcRow + (long)(x + xmin) * 3;
                        int w = weights[wBase + x];
                        ss0 += src[p] * w;
                        ss1 += src[p + 1] * w;
                        ss2 += src[p + 2] * w;
                    }

                    long q = dstRow + (long)xx * 3;
                    dst[q] = Clip8(ss0 >> PrecisionBits);
                    dst[q + 1] = Clip8(ss1 >> PrecisionBits);
                    dst[q + 2] = Clip8(ss2 >> PrecisionBits);
                }
            });
            return dst;
        }

        private static byte[] ResampleVertical(byte[] src, int srcW, int srcH, int outH,
            int ksize, int[] bounds, int[] weights)
        {
            byte[] dst = new byte[(long)srcW * outH * 3];
            Parallel.For(0, outH, yy =>
            {
                int ymin = bounds[yy * 2 + 0];
                int ycnt = bounds[yy * 2 + 1];
                long dstRow = (long)yy * srcW * 3;
                long wBase = (long)yy * ksize;

                for (int xx = 0; xx < srcW; xx++)
                {
                    int ss0 = 1 << (PrecisionBits - 1);
                    int ss1 = 1 << (PrecisionBits - 1);
                    int ss2 = 1 << (PrecisionBits - 1);

                    for (int y = 0; y < ycnt; y++)
                    {
                        long p = ((long)(y + ymin) * srcW + xx) * 3;
                        int w = weights[wBase + y];
                        ss0 += src[p] * w;
                        ss1 += src[p + 1] * w;
                        ss2 += src[p + 2] * w;
                    }

                    long q = dstRow + (long)xx * 3;
                    dst[q] = Clip8(ss0 >> PrecisionBits);
                    dst[q + 1] = Clip8(ss1 >> PrecisionBits);
                    dst[q + 2] = Clip8(ss2 >> PrecisionBits);
                }
            });
            return dst;
        }

        internal static byte[] Resize(byte[] src, int srcW, int srcH, int dstW, int dstH)
        {
            if (srcW == dstW && srcH == dstH) return src;
            if (srcW != dstW)
            {
                int k = PrecomputeWeights(srcW, dstW, out int[] bounds, out int[] weights);
                src = ResampleHorizontal(src, srcW, srcH, dstW, k, bounds, weights);
            }
            if (srcH != dstH)
            {
                int k = PrecomputeWeights(srcH, dstH, out int[] bounds, out int[] weights);
                src = ResampleVertical(src, dstW, srcH, dstH, k, bounds, weights);
            }
            return src;
        }
}
