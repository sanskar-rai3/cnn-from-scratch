/*
 * Convolutional Neural Network From Scratch in C
 *
 * Copyright (C) 2026 Sanskar Rai 
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#ifndef CONV2D_H
#define CONV2D_H

#include "tensor.h"

typedef struct {
    Tensor weights; // [out_ch, in_ch, kh, kw]
    Tensor biases;  // [out_ch]

    // usize stride;
    // isize padding;
} Conv2D;

typedef struct {
    usize in_ch;
    usize out_ch;

    usize kernel_height;
    usize kernel_width;

    // usize stride;
    // isize padding;
} Conv2DConfig;

Error conv2d_init(Conv2D *conv2d_layer, const Conv2DConfig *config);
void conv2d_destroy(Conv2D *conv2d_layer);

Error conv2d_forward(Tensor *output, Conv2D *conv2d_layer, const Tensor *input);

#endif /* CONV2D_H */
