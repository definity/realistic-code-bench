from realistic_code_bench.assemble import assemble, entry_name, pick_code

# Problem 1 of each dataset (separate_paren_groups), as the kit sends it
GO = 'package separate_paren_groups_test\n\nimport (\n    "testing"\n    "fmt"\n)\n\n// Input to this function is a string containing multiple groups of nested parentheses. Your goal is to\n// separate those group into separate strings and return the list of those.\n// Separate groups are balanced (each open brace is properly closed) and not nested within each other\n// Ignore any spaces in the input string.\n// >>> separate_paren_groups("( ) (( )) (( )( ))")\n// []string{"()", "(())", "(()())"}\nfunc separate_paren_groups(paren_string string) []string {'
CPP = '#include<assert.h>\n#include<bits/stdc++.h>\n// Input to this function is a string containing multiple groups of nested parentheses. Your goal is to\n// separate those group into separate strings and return the vector of those.\n// Separate groups are balanced (each open brace is properly closed) and not nested within each other\n// Ignore any spaces in the input string.\n// >>> separate_paren_groups(("( ) (( )) (( )( ))"))\n// (std::vector<std::string>({(std::string)"()", (std::string)"(())", (std::string)"(()())"}))\nstd::vector<std::string> separate_paren_groups(std::string paren_string) {'
PY = 'from typing import List\n\n\ndef separate_paren_groups(paren_string: str) -> List[str]:\n    """ Input to this function is a string containing multiple groups of nested parentheses. Your goal is to\n    separate those group into separate strings and return the list of those.\n    Separate groups are balanced (each open brace is properly closed) and not nested within each other\n    Ignore any spaces in the input string.\n    >>> separate_paren_groups(\'( ) (( )) (( )( ))\')\n    [\'()\', \'(())\', \'(()())\']\n    """'


def test_entry_names():
    assert entry_name(GO, "go") == "separate_paren_groups"
    assert entry_name(CPP, "cpp") == "separate_paren_groups"
    assert entry_name(PY, "py") == "separate_paren_groups"


GO_ANSWER = """Here you go:
```go
package main

import (
    "strings"
    "fmt"
    "reflect"
)

func helper(s string) string { return strings.TrimSpace(s) /* } */ }

func separate_paren_groups(paren_string string) []string {
    x := "}{"
    _ = x
    return []string{helper(paren_string)}
}

func main() {
    fmt.Println(separate_paren_groups("()"))
}

func TestFoo(t *testing.T) { if !reflect.DeepEqual(1, 1) { t.Fail() } }
```
Explanation..."""


def test_go_assembly():
    p = assemble(GO, pick_code(GO_ANSWER, "separate_paren_groups", "go"), "go")
    assert p.startswith("package separate_paren_groups_test")
    assert '"strings"' in p and p.count('"fmt"') == 1
    assert "reflect" not in p and "func main" not in p and "TestFoo" not in p
    assert "func helper" in p and 'x := "}{"' in p


def test_cpp_assembly():
    c = """```cpp
#include <vector>
#include <string>
std::vector<std::string> separate_paren_groups(std::string paren_string) {
    return {paren_string};
}
int main() { return 0; }
```"""
    p = assemble(CPP, pick_code(c, "separate_paren_groups", "cpp"), "cpp")
    assert "int main" not in p
    assert p.rstrip().endswith("namespace bench_tests_ {")
    assert "#include<bits/stdc++.h>" in p.replace(" ", "")


def test_python_assembly():
    a = """```python
from typing import List
import re

def separate_paren_groups(paren_string: str) -> List[str]:
    return []

if __name__ == "__main__":
    print(separate_paren_groups("()"))
```"""
    p = assemble(PY, pick_code(a, "separate_paren_groups", "py"), "py")
    assert "__main__" not in p and "import re" in p


def test_body_only_falls_back():
    assert assemble(GO, "    return nil\n}", "go") is None
