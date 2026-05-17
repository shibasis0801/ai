#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "matrix.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_ai_cpp, module) {
    module.doc() = "Tiny C++ kernels for the AI study repo.";

    py::class_<ai_cpp::Matrix>(module, "Matrix")
        .def(py::init<>())
        .def(py::init<std::size_t, std::size_t, double>(), py::arg("rows"), py::arg("cols"), py::arg("fill") = 0.0)
        .def_static("from_nested", &ai_cpp::Matrix::from_nested, py::arg("nested"))
        .def("to_nested", &ai_cpp::Matrix::to_nested)
        .def("at", static_cast<double (ai_cpp::Matrix::*)(std::size_t, std::size_t) const>(&ai_cpp::Matrix::at),
             py::arg("row"), py::arg("col"))
        .def("set",
             [](ai_cpp::Matrix& matrix, std::size_t row, std::size_t col, double value) {
                 matrix.at(row, col) = value;
             },
             py::arg("row"), py::arg("col"), py::arg("value"))
        .def_readonly("rows", &ai_cpp::Matrix::rows)
        .def_readonly("cols", &ai_cpp::Matrix::cols)
        .def_property_readonly("shape", [](const ai_cpp::Matrix& matrix) {
            return py::make_tuple(matrix.rows, matrix.cols);
        })
        .def("__repr__", &ai_cpp::Matrix::repr);

    module.def("cross_correlate2d", &ai_cpp::cross_correlate2d, py::arg("input"), py::arg("kernel"),
               py::arg("stride") = 1, py::arg("padding") = 0,
               "Run a 2D cross-correlation with optional zero padding.");
}
