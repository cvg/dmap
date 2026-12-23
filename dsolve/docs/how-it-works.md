# How it works

This page follows a problem from its Python declaration to the kernels that solve it. You do not need it to use dsolve.

The code blocks of this page run in order, as one script, from the folder `examples/`.

## The structure that is used

Dense bundle adjustment has two kinds of unknowns. There are a few thousand **camera unknowns**: poses, intrinsics and one depth scale per view. There can be millions of **landmark unknowns**, here one inverse depth per pixel.

A match connects one landmark with two views. No match connects two landmarks. So, for fixed cameras, every depth could be solved alone. Linear algebra has a name for using this, the **Schur complement**. Each iteration has five parts:

1. **Linearise.** For every match, compute the residual, its derivatives and the weight from the loss.
2. **Eliminate.** For every landmark, sum up its matches and subtract its share from the equations of the cameras it touches.
3. **Solve** the remaining system, which has only camera unknowns.
4. **Substitute back.** Compute the step of every depth from the step of the cameras.
5. **Evaluate** the cost at the new point and accept or reject the step.

The matches take nearly all the memory. Parts 1 and 2 therefore run in one kernel where possible, so that the derivatives of the matches need not be stored in between.

The steps are Levenberg-Marquardt steps, and the rules for accepting a step, changing the trust region and stopping are those of Ceres Solver.

## From formulas to expressions

A problem is a list of unknowns, a list of factors and a few settings. `dense.problem` fills it in, and you can look at it:

```python
import dsolve
from dense_ba import make_scene
from dsolve import dense, expr

problem = dense.problem(make_scene()[0])
print(list(problem.families), list(problem.landmark_families), list(problem.factors))
```

Each factor holds a residual formula in Python. dsolve calls the formula once, with symbols in place of numbers, and records the operations in an **expression graph**. The same happens for the loss and the camera model. Derivatives are computed on the graph, as new expressions:

```python
graph = expr.Graph()
x, y = graph.input("x"), graph.input("y")
length = expr.sqrt(x * x + y * y)
slope = expr.diff(length, x)
print(expr.evaluate([length, slope], {"x": 3.0, "y": 4.0}))  # [5.0, 0.6]
```

Equal parts of a graph are kept once. When a derivative uses a quantity that the residual already has, the kernel computes it once as well.

Because formulas are recorded and not called, your own loss, factor or camera takes the same way as the built-in ones.

## The plan

The declaration becomes a **plan**: the five parts above as a list of operations, each with the arrays it reads and writes. The plan says what is computed. It does not say how the work is laid out on the card.

Next dsolve chooses a set of kernels that can run the plan.

- The **dense class** fits dense bundle adjustment. One kernel handles all matches of a landmark, because every landmark of a view is matched into the same target views.
- The **general class** accepts any combination of factors. It stores more and works in double precision.
- On the CPU every operation runs as plain PyTorch code in double precision. This is the **CPU reference**.

The choice depends only on the form of the problem: the factors, the loss, which parameters are free, number types and the card. It does not depend on your numbers. This is why one compiled class serves many scenes.

```python
compiled = dsolve.compile(problem, device="cpu")
with compiled.prepare(problem) as scene:
    print(scene.explain())  # which class, and how the camera system is solved
```

## The kernels

For CUDA the generator writes each kernel as a program in [Triton](https://github.com/triton-lang/triton), a Python dialect that compiles to GPU code. It inserts the expressions of your formulas, with their derivatives, into the loops of the class. A few numbers such as tile sizes and the number of warps come from measurements on each card.

The text is plain Python, and you can read it. Kernels are kept in `~/.cache`, in a folder named after the package, with one folder for each version and card architecture inside. This lists them, if you have compiled for CUDA on this machine:

```python
from pathlib import Path

kernels = sorted(Path.home().glob(".cache/*/*/sm_*/gen_*.py"))
print(len(kernels), "kernels")
if kernels:
    print(kernels[0].read_text()[:2000])
```

`gen_observation` linearises the matches of one factor and eliminates the landmarks. `gen_owned_backsub` computes the steps of the depths. `gen_merit` evaluates the cost of one factor. This is the heart of the `gen_merit` kernel, without its comments, for a factor whose residual is 1 - inverse depth * measured depth:

```text
o = tl.program_id(0) * B + tl.arange(0, B)
m = o < N
ix0 = tl.load(I0 + o, mask=m, other=0)
ix1 = tl.load(I1 + o, mask=m, other=0)
i_v0_0 = tl.load(V0 + ix0 * S0, mask=m, other=0.0)
i_v1_0 = tl.load(V1 + ix1 * S1, mask=m, other=0.0)
e3 = (i_v0_0 * i_v1_0)
e4 = (1.0 - e3)
e5 = (e4 * e4)
tl.store(Cost + o, e5, mask=m)
```

The first four lines find the rows of this part of the kernel. The next two read the inverse depth and the measurement. The three lines named `e` are the formula, one line per node of the expression graph, and the last line stores the squared residual. A kernel for matches has the same parts and is much longer, because it holds both poses, the camera and all derivatives.

The folder is a cache. You can delete it at any time, and kernels are then written and compiled again. Editing a file in it is not a way to change a kernel.

## The CPU reference

`device="cpu"` runs the same plan, with the same expressions and the same trust region rules, and no generated kernel. It is slow and simple. Use it

- to develop without a card,
- to check an own loss, factor or camera in double precision,
- to see whether a surprising GPU result comes from the problem or from single precision.

On a fixed number of CPU threads it gives the same result every time.

## Precision

On CUDA the dense class mixes precisions:

| Quantity | Precision |
|---|---|
| unknowns, and the system of camera unknowns | double |
| residuals, derivatives and weights of a match | single |
| sums within a part of a kernel | single |
| sums over the whole problem, the cost included | double |
| solve of the camera system, below 1,024 unknowns | double |
| solve of the camera system, from 1,024 unknowns | single precision factor, refined in double, with a full double precision solve if the check fails |

A match is a measurement with an error of a fraction of a pixel, so single precision is enough for each one. Sums over millions of them are not safe in single precision, so those are double.

[limits.md](limits.md#precision) says what this means for your results.
