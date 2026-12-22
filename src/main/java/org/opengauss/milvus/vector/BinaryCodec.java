/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * openGauss is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *          http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

package org.opengauss.milvus.vector;

import com.google.gson.JsonElement;

import org.opengauss.milvus.schema.Checks;
import org.opengauss.milvus.schema.FieldDefinition;

import java.nio.ByteBuffer;

/** Exact binary wire bytes to fixed SQL bit strings. */
final class BinaryCodec {
    private BinaryCodec() {}

    static String encode(FieldDefinition field, JsonElement value) {
        Checks.require(
                value != null
                        && value.isJsonArray()
                        && value.getAsJsonArray().size() == field.getDimension() / 8,
                "Binary vector byte dimension mismatch");
        ByteBuffer bytes;
        try {
            bytes = ByteBuffer.class.cast(field.convertValue(value));
        } catch (io.milvus.exception.ParamException | IllegalArgumentException failure) {
            Checks.require(false, "Invalid binary bytes");
            throw new IllegalStateException("Invalid binary bytes");
        }
        return encodeBits(bytes);
    }

    static String query(ByteBuffer data) {
        // openGauss bit input accepts X-prefixed hex, preserving leading zeros.
        StringBuilder hex = new StringBuilder(1 + 2 * data.limit()).append('X');
        for (int i = 0; i < data.limit(); i++) {
            int value = Byte.toUnsignedInt(data.get(i));
            hex.append(Character.forDigit(value >>> 4, 16));
            hex.append(Character.forDigit(value & 15, 16));
        }
        return hex.toString();
    }

    static String encodeBits(ByteBuffer data) {
        ByteBuffer bytes = data.asReadOnlyBuffer();
        StringBuilder bits = new StringBuilder(bytes.limit() * Byte.SIZE);
        for (int index = 0; index < bytes.limit(); index++) {
            byte item = bytes.get(index);
            for (int bit = 7; bit >= 0; bit--) {
                bits.append(((item >>> bit) & 1) == 1 ? '1' : '0');
            }
        }
        return bits.toString();
    }

    static ByteBuffer decode(String text) {
        Checks.require(
                text.length() % 8 == 0 && text.matches("[01]+"), "Invalid stored binary vector");
        byte[] bytes = new byte[text.length() / 8];
        for (int i = 0; i < bytes.length; i++) {
            bytes[i] = (byte) Integer.parseInt(text.substring(i * 8, i * 8 + 8), 2);
        }
        return ByteBuffer.wrap(bytes);
    }
}
