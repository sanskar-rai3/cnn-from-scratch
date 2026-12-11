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

#include "tensor.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <math.h>

static bool tensor_is_valid(const Tensor *t) {
    return t && t->rank > 0 && t->shape && t->strides && t->data && t->size > 0;
}

static bool tensor_size(usize *size, usize rank, const usize *shape) {
    if (!rank || !shape || !size)
        return false;

    usize total = 1;
    for (usize i = 0; i < rank; i++) {
        if (!shape[i] || total > SIZE_MAX / shape[i])
            return false;

        total *= shape[i];
    }

    if (total > SIZE_MAX / sizeof(f32))
        return false;

    *size = total;

    return true;
}

static Error tensor_build_strides(usize *strides, usize rank, const usize *shape) {
    if (!strides || !rank || !shape)
        return ERROR_INVALID_ARG;

    strides[rank - 1] = 1;
    for (usize i = rank - 1; i > 0; i--) {
        if (strides[i] > SIZE_MAX / shape[i])
            return ERROR_INVALID_ARG;

        strides[i - 1] = strides[i] * shape[i];
    }

    return ERROR_OK;
}

Error tensor_create(Tensor *t, usize rank, const usize *shape) {
    if (!t || !shape || !rank)
        return ERROR_INVALID_ARG;

    usize size;
    if (!tensor_size(&size, rank, shape))
        return ERROR_INVALID_ARG;

    Tensor tmp;

    if (rank > SIZE_MAX / sizeof(usize))
        return ERROR_INVALID_ARG;

    tmp.shape = malloc(rank * sizeof(*tmp.shape));
    if (!tmp.shape)
        return ERROR_ALLOCATION_FAILED;

    memcpy(tmp.shape, shape, rank * sizeof(*tmp.shape));

    tmp.strides = malloc(rank * sizeof(*tmp.strides));
    if (!tmp.strides) {
        free(tmp.shape);

        return ERROR_ALLOCATION_FAILED;
    }

    Error err = tensor_build_strides(tmp.strides, rank, tmp.shape);
    if (err != ERROR_OK) {
        free(tmp.strides);
        free(tmp.shape);

        return err;
    }

    tmp.data = malloc(size * sizeof(*tmp.data));
    if (!tmp.data) {
        free(tmp.strides);
        free(tmp.shape);

        return ERROR_ALLOCATION_FAILED;
    }

    tmp.rank = rank;
    tmp.size = size;

    *t = tmp;

    return ERROR_OK;
}

void tensor_destroy(Tensor *t) {
    if (!t)
        return;

    free(t->data);
    free(t->shape);
    free(t->strides);

    *t = (Tensor){0};
}

Error tensor_copy(Tensor *dest, const Tensor *src) {
    if (!dest || !tensor_is_valid(src) || dest == src)
        return ERROR_INVALID_ARG;

    Tensor tmp;
    Error err = tensor_create(&tmp, src->rank, src->shape);
    if (err != ERROR_OK)
        return err;

    memcpy(tmp.data, src->data, src->size * sizeof(*src->data));

    tensor_destroy(dest);
    *dest = tmp;

    return ERROR_OK;
}

Error tensor_fill(Tensor *t, f32 val) {
    if (!tensor_is_valid(t))
        return ERROR_INVALID_ARG;

    for (usize i = 0; i < t->size; i++)
        t->data[i] = val;

    return ERROR_OK;
}

Error tensor_get(f32 *ret, const Tensor *t, const usize *index) {
    if (!ret || !tensor_is_valid(t) || !index)
        return ERROR_INVALID_ARG;

    usize offset = 0;
    for (usize i = 0; i < t->rank; i++) {
        if (index[i] >= t->shape[i])
            return ERROR_INVALID_ARG;

        offset += index[i] * t->strides[i];
    }

    *ret = t->data[offset];

    return ERROR_OK;
}

Error tensor_set(Tensor *t, const usize *index, f32 val) {
    if (!tensor_is_valid(t) || !index)
        return ERROR_INVALID_ARG;

    usize offset = 0;
    for (usize i = 0; i < t->rank; i++) {
        if (index[i] >= t->shape[i])
            return ERROR_INVALID_ARG;

        offset += index[i] * t->strides[i];
    }

    t->data[offset] = val;

    return ERROR_OK;
}

Error tensor_max(f32 *ret, const Tensor *t) {
    if (!ret || !tensor_is_valid(t))
        return ERROR_INVALID_ARG;

    f32 max = t->data[0];
    for (usize i = 1; i < t->size; i++) {
        if (t->data[i] > max)
            max = t->data[i];
    }

    *ret = max;

    return ERROR_OK;
}

Error tensor_min(f32 *ret, const Tensor *t) {
    if (!ret || !tensor_is_valid(t))
        return ERROR_INVALID_ARG;

    f32 min = t->data[0];
    for (usize i = 1; i < t->size; i++) {
        if (t->data[i] < min)
            min = t->data[i];
    }

    *ret = min;

    return ERROR_OK;
}

Error tensor_sum(f32 *ret, const Tensor *t) {
    if (!ret || !tensor_is_valid(t))
        return ERROR_INVALID_ARG;

    f32 sum = 0.0f;
    for (usize i = 0; i < t->size; i++)
        sum += t->data[i];

    *ret = sum;

    return ERROR_OK;
}

static bool tensor_same_shape(const Tensor *a, const Tensor *b) {
    if (!tensor_is_valid(a) || !tensor_is_valid(b) ||
        a->rank != b->rank || a->size != b->size)
        return false;

    for (usize i = 0; i < a->rank; i++) {
        if (a->shape[i] != b->shape[i])
            return false;
    }

    return true;
}

Error tensor_hadamard_multiply(Tensor *output, const Tensor *a, const Tensor *b) {
    if (!tensor_same_shape(a, b) || !tensor_same_shape(output, a))
        return ERROR_INVALID_ARG;

    for (usize i = 0; i < output->size; i++)
        output->data[i] = a->data[i] * b->data[i];

    return ERROR_OK;
}

Error tensor_scalar_multiply(Tensor *output, const Tensor *t, f32 scalar) {
    if (!tensor_same_shape(output, t))
        return ERROR_INVALID_ARG;

    for (usize i = 0; i < output->size; i++)
        output->data[i] = scalar * t->data[i];

    return ERROR_OK;
}

Error tensor_matrix_multiply(Tensor *output, const Tensor *a, const Tensor *b) {
    if (!tensor_is_valid(output) ||
        !tensor_is_valid(a) || !tensor_is_valid(b) ||
        a->rank != 2 || b->rank != 2 || output->rank != 2)
        return ERROR_INVALID_ARG;
   
    // Checking the dimensions of the matrices.
    if (a->shape[1] != b->shape[0])
        return ERROR_INVALID_ARG;

    usize m = a->shape[0]; 
    usize n = a->shape[1]; 
    usize p = b->shape[1]; 

    // Checking output dimensions.
    if (output->shape[0] != m || output->shape[1] != p)
        return ERROR_INVALID_ARG;

    Error err = ERROR_OK;
    for (usize i = 0; i < m; i++) {
        for (usize j = 0; j < p; j++) {
            f32 sum = 0.0f;

            for (usize k = 0; k < n; k++) {
                usize a_idx[] = {i, k};
                usize b_idx[] = {k, j};

                f32 a_val, b_val;

                err = tensor_get(&a_val, a, a_idx);
                if (err != ERROR_OK)
                    return err;

                err = tensor_get(&b_val, b, b_idx);
                if (err != ERROR_OK)
                    return err;

                sum += a_val * b_val;
            }

            usize output_idx[] = {i, j};

            err = tensor_set(output, output_idx, sum);
            if (err != ERROR_OK)
                return err;
        }
    }

    return ERROR_OK;
}

Error tensor_matrix_add_row_inplace(Tensor *t, const Tensor *row) {
    if (!tensor_is_valid(t) || !tensor_is_valid(row))
        return ERROR_INVALID_ARG;

    if (t->rank != 2 || row->rank != 1)
        return ERROR_INVALID_ARG;

    if (t->shape[1] != row->shape[0])
        return ERROR_INVALID_ARG;

    usize index[2];
    usize row_index;

    for (usize r = 0; r < t->shape[0]; r++) {
        index[0] = r;
        for (usize c = 0; c < t->shape[1]; c++) {
            index[1] = c;
            row_index = c;

            f32 val, row_val;

            tensor_get(&val, t, index);
            tensor_get(&row_val, row, &row_index);
            tensor_set(t, index, val + row_val);
        }
    }

    return ERROR_OK;
}

static f32 random_float(f32 min, f32 max) {
    static bool seeded;
    if (!seeded) {
        srand((unsigned int)time(NULL));
        seeded = true;
    }

    f32 scale = (f32)rand() / (f32)RAND_MAX;
    return min + scale * (max - min);
}

Error tensor_randomize(Tensor *t, f32 min, f32 max) {
    if (!tensor_is_valid(t) || !isfinite(min) || !isfinite(max) || min > max)
        return ERROR_INVALID_ARG;

    for (usize i = 0; i < t->size; i++)
        t->data[i] = random_float(min, max);

    return ERROR_OK;
}

Error tensor_he_uniform(Tensor *t, usize fan_in) {
    if (!tensor_is_valid(t) || !fan_in)
        return ERROR_INVALID_ARG;

    f32 limit = sqrtf(6.0f / (f32)fan_in);

    return tensor_randomize(t, -limit, limit);
}

Error tensor_xavier_uniform(Tensor *t, usize fan_in, usize fan_out) {
    if (!tensor_is_valid(t) || !fan_in || !fan_out ||
        fan_in > SIZE_MAX - fan_out)
        return ERROR_INVALID_ARG;

    f32 limit = sqrtf(6.0f / (f32)(fan_in + fan_out));

    return tensor_randomize(t, -limit, limit);
}

Error tensor_flatten(Tensor *t) {
    if (!tensor_is_valid(t))
        return ERROR_INVALID_ARG;

    usize *shape = malloc(sizeof(*shape));
    if (!shape)
        return ERROR_ALLOCATION_FAILED;

    usize *strides = malloc(sizeof(*strides));
    if (!strides) {
        free(shape);
        return ERROR_ALLOCATION_FAILED;
    }

    shape[0] = t->size;
    strides[0] = 1;

    free(t->shape);
    free(t->strides);

    t->shape = shape;
    t->strides = strides;
    t->rank = 1;

    return ERROR_OK;
}

Error tensor_reshape(Tensor *t, usize rank, const usize *shape) {
    if (!tensor_is_valid(t) || !shape || !rank ||
        rank > SIZE_MAX / sizeof(usize))
        return ERROR_INVALID_ARG;

    usize size;
    if (!tensor_size(&size, rank, shape) || size != t->size)
        return ERROR_INVALID_ARG;

    usize *new_shape = malloc(rank * sizeof(*new_shape));
    if (!new_shape)
        return ERROR_ALLOCATION_FAILED;

    memcpy(new_shape, shape, rank * sizeof(*new_shape));

    usize *new_strides = malloc(rank * sizeof(*new_strides));
    if (!new_strides) {
        free(new_shape);

        return ERROR_ALLOCATION_FAILED;
    }

    Error err = tensor_build_strides(new_strides, rank, new_shape);
    if (err != ERROR_OK) {
        free(new_strides);
        free(new_shape);

        return err;
    }

    free(t->shape);
    free(t->strides);

    t->shape = new_shape;
    t->strides = new_strides;
    t->rank = rank;

    return ERROR_OK;
}

void tensor_print_shape(const Tensor *t) {
    printf("Tensor(shape = ");
    printf("[");
    
    for (usize i = 0; i < t->rank; i++) {
        if (i > 0)
            printf(", ");
    
        printf("%zu", t->shape[i]);
    }
    
    printf("]");
    printf(", size = %zu)\n", t->size);
}

#define TENSOR_PRINT_MAX_ITEMS 15
#define TENSOR_PRINT_PRECISION 3

static void print_indent_(usize depth) {
    for (usize i = 0; i < depth; i++)
        printf("  ");
}

static void print_limits_(usize count, usize *head, usize *tail) {
    if (count > TENSOR_PRINT_MAX_ITEMS) {
        *head = (TENSOR_PRINT_MAX_ITEMS + 1) / 2;
        *tail = TENSOR_PRINT_MAX_ITEMS / 2;
    } else {
        *head = count;
        *tail = 0;
    }
}

static void print_vector_(const Tensor *t, usize offset) {
    usize dim    = t->rank - 1;
    usize count  = t->shape[dim];
    usize stride = t->strides[dim];
    usize head, tail;
    print_limits_(count, &head, &tail);

    printf("[");
    for (usize i = 0; i < head; i++) {
        if (i > 0) printf(", ");
        printf("%.*f", TENSOR_PRINT_PRECISION, t->data[offset + i * stride]);
    }
    if (tail > 0) {
        printf(", ...");
        for (usize i = count - tail; i < count; i++)
            printf(", %.*f", TENSOR_PRINT_PRECISION, t->data[offset + i * stride]);
    }
    printf("]");
}

static void tensor_print_recursive_(const Tensor *t, usize dim, usize offset, usize depth) {
    if (dim == t->rank - 1) {
        print_vector_(t, offset);
        return;
    }

    usize count = t->shape[dim];
    usize head, tail;
    print_limits_(count, &head, &tail);

    printf("[\n");

    for (usize i = 0; i < head; i++) {
        print_indent_(depth + 1);
        tensor_print_recursive_(t, dim + 1, offset + i * t->strides[dim], depth + 1);
        if (i < head - 1 || tail > 0) printf(",");
        printf("\n");
    }

    if (tail > 0) {
        printf("\n");
        print_indent_(depth + 1);
        printf("...,\n\n");
        for (usize i = count - tail; i < count; i++) {
            print_indent_(depth + 1);
            tensor_print_recursive_(t, dim + 1, offset + i * t->strides[dim], depth + 1);
            if (i < count - 1) printf(",");
            printf("\n");
        }
    }

    print_indent_(depth);
    printf("]");
}

void tensor_print(const Tensor *t) {
    printf("Tensor {\n");
    printf("  rank: %zu\n", t->rank);
    printf("  shape: [");
    for (usize i = 0; i < t->rank; i++) {
        if (i > 0) printf(", ");
        printf("%zu", t->shape[i]);
    }
    printf("]\n");
    printf("  size: %zu\n", t->size);
    printf("  data:\n  ");

    if (t->rank == 0)
        printf("%.*f", TENSOR_PRINT_PRECISION, t->data[0]);   // for scalar
    else
        tensor_print_recursive_(t, 0, 0, 1);

    printf("\n}\n");
}