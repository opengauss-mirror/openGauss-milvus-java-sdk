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

import org.opengauss.milvus.OpenGaussMilvusException;
import org.opengauss.milvus.WriteOptions;
import org.opengauss.milvus.connection.SqlContext;

import io.milvus.v2.exception.ErrorCode;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.SQLException;
import java.util.List;
import java.util.Optional;

/** Prepares one complete COPY binary payload before any row changes. */
final class BinaryRows implements AutoCloseable {
    private static final byte[] SIGNATURE = {'P', 'G', 'C', 'O', 'P', 'Y', '\n', (byte) 0xff, '\r', '\n', 0};

    private final long bytes;
    private final int wireBuffer;
    private final ByteBufferOutput memory;
    private final Path spill;
    private final byte[] partitionValue;

    private BinaryRows(long bytes, int bufferBytes, byte[] partitionValue) throws IOException {
        this.bytes = bytes;
        this.partitionValue = partitionValue;
        this.wireBuffer = Math.min(bufferBytes, 64 * 1024);
        if (bytes <= bufferBytes) {
            memory = new ByteBufferOutput((int) bytes);
            spill = null;
        } else {
            spill = Files.createTempFile("og-milvus-copy-", ".bin");
            memory = null;
        }
    }

    static Optional<BinaryRows> allocate(SqlContext sql, WriteOptions options, List<List<Object>> values,
            String partition) throws SQLException {
        if (!options.isBinaryEnabled() || values.size() < options.getMinRows() || !sql.supportsCopy()) {
            return Optional.empty();
        }
        byte[] partitionValue = partition == null ? null : utf8(partition);
        long bytes = 21L;
        for (List<Object> row : values) {
            bytes += 14L + 4L * row.size() + (partitionValue == null ? 0 : 4 + partitionValue.length);
            for (Object value : row) {
                if (value != null) {
                    bytes += utf8(value).length;
                }
                if (bytes > options.getMaxBytes()) {
                    return Optional.empty();
                }
            }
        }
        try {
            return Optional.of(new BinaryRows(bytes, options.getBufferBytes(), partitionValue));
        } catch (IOException failure) {
            throw fileError("Cannot prepare the binary write buffer");
        }
    }

    void write(List<List<Object>> values) {
        try {
            writeFrame(values);
        } catch (IOException failure) {
            throw fileError("Cannot prepare the binary write buffer");
        }
    }

    private void writeFrame(List<List<Object>> values) throws IOException {
        try (OutputStream target = memory == null ? Files.newOutputStream(spill) : memory;
                DataOutputStream output = new DataOutputStream(target)) {
            output.write(SIGNATURE);
            output.writeInt(0);
            output.writeInt(0);
            long index = 0L;
            for (List<Object> row : values) {
                output.writeShort(row.size() + (partitionValue == null ? 1 : 2));
                output.writeInt(Long.BYTES);
                output.writeLong(index++);
                for (Object value : row) {
                    if (value == null) {
                        output.writeInt(-1);
                    } else {
                        writeValue(output, value);
                    }
                }
                if (partitionValue != null) {
                    output.writeInt(partitionValue.length);
                    output.write(partitionValue);
                }
            }
            output.writeShort(-1);
        }
        long actual = memory == null ? Files.size(spill) : memory.size();
        if (actual != bytes) {
            throw new IOException("Binary frame sizing changed");
        }
    }

    private static void writeValue(DataOutputStream output, Object value) throws IOException {
        byte[] bytes = utf8(value);
        output.writeInt(bytes.length);
        output.write(bytes);
    }

    private static byte[] utf8(Object value) {
        return value.toString().getBytes(StandardCharsets.UTF_8);
    }

    long copy(SqlContext sql, String stage) throws SQLException {
        try (InputStream input = memory == null ? Files.newInputStream(spill) : memory.input()) {
            return sql.copyIn("COPY " + stage + " FROM STDIN WITH BINARY", input, wireBuffer);
        } catch (IOException failure) {
            throw fileError("Binary write buffer could not be transferred");
        }
    }

    @Override
    public void close() {
        if (spill != null) {
            try {
                Files.deleteIfExists(spill);
            } catch (IOException failure) {
                throw fileError("Cannot release the binary write buffer");
            }
        }
    }

    private static OpenGaussMilvusException fileError(String message) {
        return new OpenGaussMilvusException(ErrorCode.CLIENT_ERROR, message, null, "not_started");
    }

    private static final class ByteBufferOutput extends ByteArrayOutputStream {
        private ByteBufferOutput(int size) {
            super(size);
        }

        private InputStream input() {
            return new ByteArrayInputStream(buf, 0, count);
        }
    }
}
