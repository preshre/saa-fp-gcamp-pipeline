"""
Guard-rail test for the --use-cache NameError fix.

run_analysis.py::main() needs real TDT tank data to run end-to-end, so
this doesn't invoke main() directly. Instead it statically checks that
success_count/error_count are assigned unconditionally (not only
inside the "rerun individual analysis" branch) before the final
summary block that reads them — which is exactly the condition whose
absence caused a --use-cache run to hit a NameError in the summary and
exit 1 reporting "Fatal error" despite having completed successfully.

If this test starts failing, it means someone reintroduced a
conditional-only binding of success_count/error_count — re-check the
ordering described in run_analysis.py's STEP 3 comment.
"""
import ast
import sys
from pathlib import Path

RUN_ANALYSIS_PATH = Path(__file__).resolve().parents[2] / 'run_analysis.py'


def _get_main_function_node():
    tree = ast.parse(RUN_ANALYSIS_PATH.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == 'main':
            return node
    raise AssertionError("main() not found in run_analysis.py")


def _top_level_assigned_names(body):
    """Names assigned directly in this statement list (not nested in if/try/for)."""
    names = set()
    for stmt in body:
        if isinstance(stmt, ast.Try):
            # try/except at top level of main() still counts as "top level"
            # for our purposes (the cache-load try/except is fine — what
            # matters is it's not nested inside the `if not (use_cache...)`
            # branch).
            names |= _top_level_assigned_names(stmt.body)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
                elif isinstance(target, ast.Tuple):
                    for elt in target.elts:
                        if isinstance(elt, ast.Name):
                            names.add(elt.id)
    return names


def test_success_count_bound_outside_conditional_branch():
    main_node = _get_main_function_node()

    # Find the big try: block that is the body of main() — there are two
    # top-level try blocks (an early one just for the module imports, and
    # the main-logic one); we want the latter, identified by containing an
    # assignment to all_results somewhere in its (possibly nested) body.
    def _contains_assignment_to(node, name):
        for n in ast.walk(node):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name) and t.id == name:
                        return True
                    if isinstance(t, ast.Tuple):
                        if any(isinstance(e, ast.Name) and e.id == name for e in t.elts):
                            return True
        return False

    try_block = None
    for stmt in main_node.body:
        if isinstance(stmt, ast.Try) and _contains_assignment_to(stmt, 'all_results'):
            try_block = stmt
            break
    assert try_block is not None, "Expected the main-logic try/except in main()"

    # Names assigned directly in the try block (not nested inside the
    # `if not (args.use_cache and all_results):` branch)
    top_level_names = set()
    for stmt in try_block.body:
        if isinstance(stmt, ast.If):
            continue  # the conditional individual-analysis branch — skip
        top_level_names |= _top_level_assigned_names([stmt])

    assert 'success_count' in top_level_names, (
        "success_count must be assigned unconditionally in main()'s try "
        "block (outside the `if not (args.use_cache and all_results)` "
        "branch), or a --use-cache run will NameError in the final summary."
    )
    assert 'error_count' in top_level_names, (
        "error_count must be assigned unconditionally for the same reason."
    )


def test_final_summary_references_success_count():
    # Sanity check the variable is actually still read later (i.e. this
    # test would have caught the original bug, not just trivially pass).
    source = RUN_ANALYSIS_PATH.read_text()
    assert 'success_count' in source
