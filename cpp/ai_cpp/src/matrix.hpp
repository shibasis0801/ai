#pragma once

#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ai_cpp {

struct Matrix {
    std::size_t rows{0};
    std::size_t cols{0};
    std::vector<double> values{};

    Matrix() = default;

    Matrix(std::size_t row_count, std::size_t col_count, double fill = 0.0)
        : rows(row_count), cols(col_count), values(row_count * col_count, fill) {}

    Matrix(std::size_t row_count, std::size_t col_count, std::vector<double> data)
        : rows(row_count), cols(col_count), values(std::move(data)) {
        if (values.size() != rows * cols) {
            throw std::invalid_argument("Matrix data length must match rows * cols.");
        }
    }

    static Matrix from_nested(const std::vector<std::vector<double>>& nested) {
        if (nested.empty()) {
            return Matrix{};
        }

        const std::size_t row_count = nested.size();
        const std::size_t col_count = nested.front().size();
        if (col_count == 0) {
            throw std::invalid_argument("Matrix rows must not be empty.");
        }

        std::vector<double> data;
        data.reserve(row_count * col_count);

        for (const auto& row : nested) {
            if (row.size() != col_count) {
                throw std::invalid_argument("All Matrix rows must have the same length.");
            }
            data.insert(data.end(), row.begin(), row.end());
        }

        return Matrix(row_count, col_count, std::move(data));
    }

    [[nodiscard]] std::vector<std::vector<double>> to_nested() const {
        std::vector<std::vector<double>> nested(rows, std::vector<double>(cols));
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t col = 0; col < cols; ++col) {
                nested[row][col] = (*this)(row, col);
            }
        }
        return nested;
    }

    [[nodiscard]] double at(std::size_t row, std::size_t col) const {
        return (*this)(row, col);
    }

    double& at(std::size_t row, std::size_t col) {
        return (*this)(row, col);
    }

    [[nodiscard]] double operator()(std::size_t row, std::size_t col) const {
        check_index(row, col);
        return values[row * cols + col];
    }

    double& operator()(std::size_t row, std::size_t col) {
        check_index(row, col);
        return values[row * cols + col];
    }

    [[nodiscard]] std::string repr() const {
        std::ostringstream out;
        out << "Matrix(rows=" << rows << ", cols=" << cols << ")";
        return out.str();
    }

private:
    void check_index(std::size_t row, std::size_t col) const {
        if (row >= rows || col >= cols) {
            throw std::out_of_range("Matrix index is out of range.");
        }
    }
};

inline Matrix cross_correlate2d(const Matrix& input, const Matrix& kernel, int stride = 1, int padding = 0) {
    if (input.rows == 0 || input.cols == 0) {
        throw std::invalid_argument("Input matrix must be non-empty.");
    }
    if (kernel.rows == 0 || kernel.cols == 0) {
        throw std::invalid_argument("Kernel matrix must be non-empty.");
    }
    if (stride <= 0) {
        throw std::invalid_argument("Stride must be positive.");
    }
    if (padding < 0) {
        throw std::invalid_argument("Padding must be zero or positive.");
    }

    const auto padded_rows = static_cast<long long>(input.rows) + 2LL * padding;
    const auto padded_cols = static_cast<long long>(input.cols) + 2LL * padding;
    const auto kernel_rows = static_cast<long long>(kernel.rows);
    const auto kernel_cols = static_cast<long long>(kernel.cols);

    if (kernel_rows > padded_rows || kernel_cols > padded_cols) {
        throw std::invalid_argument("Kernel cannot be larger than the padded input.");
    }

    const auto out_rows = static_cast<std::size_t>((padded_rows - kernel_rows) / stride + 1);
    const auto out_cols = static_cast<std::size_t>((padded_cols - kernel_cols) / stride + 1);
    Matrix output(out_rows, out_cols, 0.0);

    for (std::size_t out_row = 0; out_row < out_rows; ++out_row) {
        for (std::size_t out_col = 0; out_col < out_cols; ++out_col) {
            double total = 0.0;

            for (std::size_t kernel_row = 0; kernel_row < kernel.rows; ++kernel_row) {
                for (std::size_t kernel_col = 0; kernel_col < kernel.cols; ++kernel_col) {
                    const auto input_row = static_cast<long long>(out_row * stride + kernel_row) - padding;
                    const auto input_col = static_cast<long long>(out_col * stride + kernel_col) - padding;

                    if (input_row >= 0 && input_row < static_cast<long long>(input.rows) &&
                        input_col >= 0 && input_col < static_cast<long long>(input.cols)) {
                        total += input(static_cast<std::size_t>(input_row), static_cast<std::size_t>(input_col)) *
                                 kernel(kernel_row, kernel_col);
                    }
                }
            }

            output(out_row, out_col) = total;
        }
    }

    return output;
}

}  // namespace ai_cpp
