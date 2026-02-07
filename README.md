# Santa 2025 5th-place solution code

[Link to the competition](https://www.kaggle.com/competitions/santa-2025/overview)

## To build C++ code

```sh
./build.sh release
```

## Create and improve solutions

### Create initial solutions

1. Set `MAKE_INITIAL_SOLUTION` to `1` that exists at the very end of the source code `Main.cpp`.
	- There is a `bool` to enforce symmetry around it. Set it to `true` if you need a symmetric initial solution.
1. Build the code.
1. Run `./release/Main n` to build the initial solution for N=`n`.
1. The solution will be saved at `out/ni.ss` (e.g. `out/64i.ss`).
	- Rename them to `out/n.best.ss` (e.g. `out/64.best.ss`) to use them as the current best solutions.
	- Or use `symm/n.ss` for the mode 4 and 5, which are described later.

### Improve solutions

1. Set `MAKE_INITIAL_SOLUTION` to `0`.
1. Build the code.
1. Run `./release/Main n [mode]` to improve the solution for N=`n` with the mode `mode` which defaults to 0.

## Improvement modes

### 0: inherit the previous or next solution

Tries to make a better solution using the previous or next solution, by adding or deleting one random tree, and then compressing the solution.

### 1: unused

Not used. Even forgot what it was for.

### 2: improve the best

Tries to improve the best solution.

### 3: unused

Used for tweaking params of the mode 2, but eventually abandoned.

### 4: improve the best in a symmetric manner

Tries to improve the best solution, enforcing the symmetry on it. You first have to prepare a symmetric solution and place it in `symm/n.ss` (e.g. `symm/64.ss`). N must be even.

### 5: inherit the previous or next solution, but in a symmetric manner

Same as the mode 0, but uses N-2 and N+2 solutions and keeps the symmetry while improving the solution. N must be even.

## Merge solutions for submission

Run `python score_cli.py --dir out --concat-out out.csv` to generate the merged csv file.
