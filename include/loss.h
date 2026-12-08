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

#ifndef LOSS_H
#define LOSS_H

#include "tensor.h"
#include "error.h"

typedef enum {
    LOSS_MEAN_SQUARED_ERROR,
    LOSS_CROSS_ENTROPY
} LossType;

Error loss_forward(float *ret, const Tensor *prediction, const Tensor *target, LossType type);

#endif /* LOSS_H */