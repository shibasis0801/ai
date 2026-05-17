from __future__ import annotations

import json

from cpp_demos import Matrix, cross_correlate2d


def run_demo() -> dict[str, object]:
    image = Matrix.from_nested(
        [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ]
    )
    kernel = Matrix.from_nested(
        [
            [1.0, 0.0],
            [0.0, -1.0],
        ]
    )
    output = cross_correlate2d(image, kernel)
    expected = [[-4.0, -4.0], [-4.0, -4.0]]

    if output.to_nested() != expected:
        raise AssertionError(f"Unexpected C++ cross-correlation output: {output.to_nested()}")

    return {
        "input_shape": image.shape,
        "kernel_shape": kernel.shape,
        "output": output.to_nested(),
        "status": "ok",
    }


def main() -> None:
    print(json.dumps(run_demo(), indent=2))


if __name__ == "__main__":
    main()
