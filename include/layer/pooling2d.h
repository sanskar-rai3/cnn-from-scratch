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

#ifndef POOLING2D_H
#define POOLING2D_H

#include "common.h"
#include "error.h"
#include "tensor.h"

typedef enum {
    POOLING2D_MAX = 0,
    POOLING2D_AVG,
    POOLING2D_MIN
} Pooling2DType;

typedef struct {
    Pooling2DType type;
    
    usize pooling_height;
    usize pooling_width;
    usize stride;
} Pooling2D;

typedef struct {
    Pooling2DType type;
    
    usize pooling_height;
    usize pooling_width;
    usize stride;
} Pooling2DConfig;

Error pooling2d_init(Pooling2D *pooling2d_layer, const Pooling2DConfig *config);
void  pooling2d_destroy(Pooling2D *pooling2d_layer);

Error pooling2d_forward(Tensor *output, Pooling2D *pooling2d_layer, const Tensor *input);

#endif /* POOLING2D_H */