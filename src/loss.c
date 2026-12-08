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

#include "loss.h"
#include "error.h"

#include <math.h>

static Error loss_mse_(f32 *ret, const Tensor *prediction, const Tensor *target) {
    f32 sum = 0.0f;
    
    for (usize i = 0; i < prediction->size; i++) {
        f32 diff = (prediction->data[i] - target->data[i]);
        sum += diff * diff;
    }

    *ret = sum / prediction->shape[0];
    
    return ERROR_OK;
}

static Error loss_cce_(f32 *ret, const Tensor *prediction, const Tensor *target) {
    f32 sum = 0.0f;

    for (usize i = 0; i < prediction->shape[0]; i++) {
        for (usize j = 0; j < prediction->shape[1]; j++) {
            usize idx = i * prediction->shape[1] + j;

            sum -= target->data[idx] * logf(prediction->data[idx]);
        }
    }

    *ret = sum / prediction->shape[0];

    return ERROR_OK;
}

Error loss_forward(f32 *ret, const Tensor *prediction, const Tensor *target, LossType type) {
    if (!ret || !prediction || !target)
        return ERROR_INVALID_ARG;
    
    switch (type) {
        case LOSS_MEAN_SQUARED_ERROR:
            return loss_mse_(ret, prediction, target);
            
        case LOSS_CROSS_ENTROPY:
            return loss_cce_(ret, prediction, target);
            
        default:
            return ERROR_UNKNOWN_TYPE;
    }
    
    return ERROR_OK;
}