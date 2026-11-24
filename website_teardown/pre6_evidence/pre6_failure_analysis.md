# Pre6 Failure Analysis — TEMPLATE

For each drawing you ran, compare Pre6's output to **your manually verified ground truth**. Record accuracy only against GT.

| Drawing | Characteristic | Ground truth | Pre6 output | Correct? | Failure type |
|---------|----------------|--------------|-------------|----------|--------------|
| D1 | e.g. stacked tol 4.15/3.97 | | | | missed / misread / hallucinated / wrong type |
| D1 | e.g. GD&T position frame | | | | |

## Patterns (fill after a few drawings)
- Where does Pre6 reliably fail? (small stacked tol? dense GD&T? rotated? hand-sketch?): 
- Where is it strong where we're weak?: 
- Any hallucinated-but-confident values? (key: these are auditability risks we can beat): 

→ Feed confirmed weaknesses into `../limitations.md` (replace `[HYPOTHESIS]` with `[OBSERVED]`) and the verifier trigger policy in `../implementation_blueprint.md`.
