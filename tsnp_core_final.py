#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
T-SNP 三进制逻辑表达式编译仿真系统 — 核心逻辑模块
====================================================
实现: 表达式解析 → AST构建 → 平衡优化 → T-SNP系统构造 → 脉冲演化仿真

严格遵循论文定义:
  - 编码: enc(x) = x+2,  dec(k) = k-2,  x∈{-1,0,1}, k∈{1,2,3}
  - NOT门: 突触权重w=4, 输出规则 a^4→a^3, a^8→a^2, a^12→a
  - AND门: 突触权重w_x=1,w_y=3, 精确匹配规则(min)
  - OR门:  突触权重w_x=1,w_y=3, 精确匹配规则(max)
  - 延迟神经元: a^k/a^k→a^k;d, k∈{1,2,3}
  - 保数传递规则: a^k/a^k→a^k, k∈{1,2,3}
  - 最小延迟补偿 + AST平衡化优化
"""

import math
from collections import defaultdict


# ============================================================
# 第一部分: 词法分析与语法分析
# ============================================================

class Token:
    """词法单元"""
    VAR = 'VAR'
    NOT = 'NOT'
    AND = 'AND'
    OR = 'OR'
    LPAREN = 'LPAREN'
    RPAREN = 'RPAREN'
    EOF = 'EOF'

    def __init__(self, type_, value):
        self.type = type_
        self.value = value

    def __repr__(self):
        return f'Token({self.type}, {self.value!r})'


class Lexer:
    """词法分析器
    支持: ~ 或 ! 表示 NOT,  & 表示 AND,  | 表示 OR
    也支持文字: NOT, AND, OR (不区分大小写)
    变量: 单个大写字母 A-Z
    """

    KEYWORDS = {
        'not': Token.NOT, 'neg': Token.NOT,
        'and': Token.AND,
        'or': Token.OR,
    }

    def __init__(self, text):
        self.text = text
        self.pos = 0

    def tokenize(self):
        tokens = []
        while self.pos < len(self.text):
            ch = self.text[self.pos]
            if ch.isspace():
                self.pos += 1
                continue
            if ch in ('~', '!', '¬'):
                tokens.append(Token(Token.NOT, ch))
                self.pos += 1
            elif ch in ('&', '∧'):
                tokens.append(Token(Token.AND, ch))
                self.pos += 1
            elif ch in ('|', '∨'):
                tokens.append(Token(Token.OR, ch))
                self.pos += 1
            elif ch == '(':
                tokens.append(Token(Token.LPAREN, ch))
                self.pos += 1
            elif ch == ')':
                tokens.append(Token(Token.RPAREN, ch))
                self.pos += 1
            elif ch.isalpha():
                start = self.pos
                while self.pos < len(self.text) and self.text[self.pos].isalpha():
                    self.pos += 1
                word = self.text[start:self.pos]
                lower = word.lower()
                if lower in self.KEYWORDS:
                    tokens.append(Token(self.KEYWORDS[lower], word))
                elif len(word) == 1 and 'A' <= word <= 'Z':
                    tokens.append(Token(Token.VAR, word))
                else:
                    raise ValueError(f"无法识别的标识符: '{word}'")
            else:
                raise ValueError(f"无法识别的字符: '{ch}'")
        tokens.append(Token(Token.EOF, None))
        return tokens


class ASTNode:
    """抽象语法树节点"""

    def __init__(self, op, children=None, var=None):
        self.op = op          # 'var', 'not', 'and', 'or'
        self.children = children or []
        self.var = var         # 仅变量节点有值
        self.T = 0            # 子系统完成时间
        self.neuron_id = None  # 输出神经元ID
        self.gate_type = None  # 'input', 'not', 'and', 'or', 'delay'
        self.delay_d = 0

    def is_leaf(self):
        return self.op == 'var'

    def copy(self):
        node = ASTNode(self.op, var=self.var)
        node.children = [c.copy() for c in self.children]
        node.T = self.T
        node.neuron_id = self.neuron_id
        node.gate_type = self.gate_type
        node.delay_d = self.delay_d
        return node

    def to_expr(self):
        if self.op == 'var':
            return self.var
        elif self.op == 'not':
            child = self.children[0].to_expr()
            if self.children[0].op in ('and', 'or'):
                return f'¬({child})'
            return f'¬{child}'
        elif self.op == 'and':
            parts = []
            for c in self.children:
                s = c.to_expr()
                if c.op == 'or':
                    s = f'({s})'
                parts.append(s)
            return '∧'.join(parts)
        elif self.op == 'or':
            parts = []
            for c in self.children:
                s = c.to_expr()
                if c.op == 'and':
                    s = f'({s})'
                parts.append(s)
            return '∨'.join(parts)

    def depth(self):
        if self.is_leaf():
            return 0
        return 1 + max(c.depth() for c in self.children)

    def collect_vars(self):
        if self.is_leaf():
            return [self.var]
        result = []
        for c in self.children:
            for v in c.collect_vars():
                if v not in result:
                    result.append(v)
        return result

    def to_tree_str(self, prefix="", is_last=True):
        connector = "└── " if is_last else "├── "
        if self.op == 'var':
            label = f"变量({self.var})"
        elif self.op == 'not':
            label = "¬ NOT"
        elif self.op == 'and':
            label = "∧ AND"
        elif self.op == 'or':
            label = "∨ OR"
        else:
            label = self.op
        result = prefix + connector + label + "\n"
        child_prefix = prefix + ("    " if is_last else "│   ")
        for i, child in enumerate(self.children):
            result += child.to_tree_str(child_prefix, i == len(self.children) - 1)
        return result


class Parser:
    """递归下降语法分析器
    文法:
      expr     → or_expr
      or_expr  → and_expr ('∨' and_expr)*
      and_expr → not_expr ('∧' not_expr)*
      not_expr → '¬' not_expr | primary
      primary  → VAR | '(' expr ')'
    """

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def current(self):
        return self.tokens[self.pos]

    def eat(self, type_):
        t = self.current()
        if t.type != type_:
            raise ValueError(f"期望 {type_}, 得到 {t.type} ({t.value!r})")
        self.pos += 1
        return t

    def parse(self):
        node = self.or_expr()
        self.eat(Token.EOF)
        return node

    def or_expr(self):
        left = self.and_expr()
        while self.current().type == Token.OR:
            self.eat(Token.OR)
            right = self.and_expr()
            left = ASTNode('or', [left, right])
        return left

    def and_expr(self):
        left = self.not_expr()
        while self.current().type == Token.AND:
            self.eat(Token.AND)
            right = self.not_expr()
            left = ASTNode('and', [left, right])
        return left

    def not_expr(self):
        if self.current().type == Token.NOT:
            self.eat(Token.NOT)
            child = self.not_expr()
            return ASTNode('not', [child])
        return self.primary()

    def primary(self):
        t = self.current()
        if t.type == Token.VAR:
            self.eat(Token.VAR)
            return ASTNode('var', var=t.value)
        elif t.type == Token.LPAREN:
            self.eat(Token.LPAREN)
            node = self.or_expr()
            self.eat(Token.RPAREN)
            return node
        else:
            raise ValueError(f"期望变量或'(', 得到 {t.type} ({t.value!r})")


def parse_expression(text):
    lexer = Lexer(text)
    tokens = lexer.tokenize()
    parser = Parser(tokens)
    return parser.parse()


# ============================================================
# 第二部分: AST平衡化优化
# ============================================================

def flatten_assoc(node, op):
    if node.op != op:
        return [node]
    result = []
    for child in node.children:
        result.extend(flatten_assoc(child, op))
    return result


def build_balanced(nodes, op):
    """
    对同类 AND/OR 连续运算链进行动态规划重构。

    与旧版仅依据叶子数量估算深度不同，本版将每个操作数子树的
    实际深度纳入代价。代价首先最小化累计同步补偿量
        D = D_left + D_right + abs(T_left - T_right)
    在累计补偿量相同时，依次选择延迟神经元较少、输出深度较小的结构。
    保留操作数顺序，不改变表达式语义。
    """
    if not nodes:
        raise ValueError("build_balanced() requires at least one operand")
    if len(nodes) == 1:
        return nodes[0]

    # dp[(i,j)] = (delay_cost, delay_neuron_count, depth, rebuilt_ast)
    dp = {}
    for i, node in enumerate(nodes):
        dp[(i, i + 1)] = (0, 0, node.depth(), node)

    for length in range(2, len(nodes) + 1):
        for i in range(0, len(nodes) - length + 1):
            j = i + length
            best = None
            for k in range(i + 1, j):
                dl, nl, tl, left = dp[(i, k)]
                dr, nr, tr, right = dp[(k, j)]
                compensation = abs(tl - tr)
                total_delay = dl + dr + compensation
                delay_neurons = nl + nr + (1 if compensation > 0 else 0)
                total_depth = max(tl, tr) + 1
                # First minimize cumulative delay compensation (paper objective).
                # On equal compensation, minimize inserted delay neurons, then depth.
                score = (total_delay, delay_neurons, total_depth,
                         abs(tl - tr), k)
                if best is None or score < best[0]:
                    best = (score, total_delay, delay_neurons, total_depth,
                            ASTNode(op, [left, right]))
            _, delay_cost, delay_neurons, depth, tree = best
            dp[(i, j)] = (delay_cost, delay_neurons, depth, tree)

    return dp[(0, len(nodes))][3]


def balance_ast(node):
    """
    AST平衡化优化：先递归优化操作数子树，再对连续同类 AND/OR
    节点执行考虑子树实际深度的动态规划重构。
    """
    if node.is_leaf():
        return node

    balanced_children = [balance_ast(c) for c in node.children]
    if node.op in ('and', 'or'):
        operands = []
        for child in balanced_children:
            operands.extend(flatten_assoc(child, node.op))
        return build_balanced(operands, node.op)

    if node.op == 'not':
        return ASTNode('not', balanced_children)
    raise ValueError(f"Unsupported AST operation: {node.op!r}")


# ============================================================
# 第三部分: T-SNP系统构造
# ============================================================

NOT_RULES = {4: 3, 8: 2, 12: 1}
AND_RULES = {4: 1, 5: 1, 6: 1, 7: 1, 8: 2, 9: 2, 10: 1, 11: 2, 12: 3}
OR_RULES = {4: 1, 5: 2, 6: 3, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3, 12: 3}


class Neuron:
    def __init__(self, nid, ntype, rules=None, delay=0, label=''):
        self.id = nid
        self.ntype = ntype
        self.rules = rules or {}
        self.delay = delay
        self.label = label
        self.spikes = 0
        self.delay_remaining = 0
        self.delay_spikes = 0

    def __repr__(self):
        return f'σ_{self.label}(id={self.id}, {self.ntype}, spikes={self.spikes})'


class Synapse:
    def __init__(self, src, dst, weight):
        self.src = src
        self.dst = dst
        self.weight = weight

    def __repr__(self):
        return f'(σ{self.src}→σ{self.dst}, w={self.weight})'


class TSNPSystem:
    def __init__(self):
        self.neurons = {}
        self.synapses = []
        self.input_ids = []
        self.output_id = None
        # 每个变量名映射到其所有出现位置对应的独立编码神经元。
        # 同一变量可共享赋值，但不共享神经元。
        self.var_map = defaultdict(list)
        self.next_id = 0
        self.total_steps = 0

    def add_neuron(self, ntype, rules=None, delay=0, label=''):
        nid = self.next_id
        self.next_id += 1
        n = Neuron(nid, ntype, rules, delay, label)
        self.neurons[nid] = n
        return nid

    def add_synapse(self, src, dst, weight):
        self.synapses.append(Synapse(src, dst, weight))

    def reset(self):
        for n in self.neurons.values():
            n.spikes = 0
            n.delay_remaining = 0
            n.delay_spikes = 0

    def set_input(self, var_values):
        if set(var_values) != set(self.var_map):
            raise ValueError("Input assignments must match the expression variables.")
        if any(val not in (-1, 0, 1) for val in var_values.values()):
            raise ValueError("Input values must be -1, 0 or 1.")
        self.reset()
        for var, val in var_values.items():
            for nid in self.var_map.get(var, []):
                self.neurons[nid].spikes = val + 2

    def neuron_by_label(self, label):
        for n in self.neurons.values():
            if n.label == label:
                return n
        return None


def compile_tsnp(ast, optimized=False):
    if optimized:
        ast = balance_ast(ast)

    sys = TSNPSystem()

    def build(node):
        if node.op == 'var':
            # 非复用映射：AST中每个变量叶节点均创建独立编码神经元。
            # 同名变量通过 set_input() 接收相同赋值，但不共享神经元。
            nid = sys.add_neuron('input',
                                 rules={k: k for k in (1, 2, 3)},
                                 label=f'{node.var}_{len(sys.var_map[node.var]) + 1}')
            sys.var_map[node.var].append(nid)
            sys.input_ids.append(nid)
            node.neuron_id = nid
            node.T = 0
            node.gate_type = 'input'
            return nid, 0

        elif node.op == 'not':
            child_id, T_child = build(node.children[0])
            nid = sys.add_neuron('not',
                                 rules=NOT_RULES.copy(),
                                 label=f'NOT_{sys.next_id}')
            sys.add_synapse(child_id, nid, 4)
            T_node = T_child + 1
            node.neuron_id = nid
            node.T = T_node
            node.gate_type = 'not'
            return nid, T_node

        elif node.op in ('and', 'or'):
            left_id, T_left = build(node.children[0])
            right_id, T_right = build(node.children[1])

            rules = AND_RULES.copy() if node.op == 'and' else OR_RULES.copy()
            gate_label = ('AND' if node.op == 'and' else 'OR') + f'_{sys.next_id}'
            nid = sys.add_neuron(node.op, rules=rules, label=gate_label)

            T_max = max(T_left, T_right)
            d_left = T_max - T_left
            d_right = T_max - T_right

            if d_left > 0:
                delay_nid = sys.add_neuron('delay',
                                           rules={k: k for k in (1, 2, 3)},
                                           delay=d_left - 1,
                                           label=f'DLY_Delta{d_left}_lambda{d_left - 1}_{sys.next_id}')
                sys.add_synapse(left_id, delay_nid, 1)
                sys.add_synapse(delay_nid, nid, 1)
            else:
                sys.add_synapse(left_id, nid, 1)

            if d_right > 0:
                delay_nid = sys.add_neuron('delay',
                                           rules={k: k for k in (1, 2, 3)},
                                           delay=d_right - 1,
                                           label=f'DLY_Delta{d_right}_lambda{d_right - 1}_{sys.next_id}')
                sys.add_synapse(right_id, delay_nid, 1)
                sys.add_synapse(delay_nid, nid, 3)
            else:
                sys.add_synapse(right_id, nid, 3)

            T_node = T_max + 1
            node.neuron_id = nid
            node.T = T_node
            node.gate_type = node.op
            return nid, T_node

    output_id, T_total = build(ast)
    sys.output_id = output_id
    sys.total_steps = T_total + 1
    return sys


# ============================================================
# 第四部分: 脉冲演化仿真引擎
# ============================================================

def simulate(sys, max_steps=50):
    """运行T-SNP系统的脉冲演化仿真

    SNP系统语义(严格按论文):
    - 每个时间步,所有神经元同步执行:
      (1) 检查规则并触发(消耗脉冲)
      (2) 所有触发产生的脉冲统一传递给后继
    - 精确匹配: a^c/a^c→a^p;d, 仅当恰好有c个脉冲时触发
    - 延迟神经元规则参数lambda表示基础传递步之外的额外等待步数；
      延迟神经元自身增加1个基础时间步，因此总补偿量Delta=lambda+1
    - 突触权重: 发射p个脉冲,后继神经元接收w*p个脉冲
    - 输出神经元发射后保留输出脉冲数(作为系统最终输出)

    关键: 同一时刻所有神经元同时检查脉冲数、同时触发、同时传递。
    延迟神经元倒计时在每步递减,到期后与普通神经元同步发射。
    """
    neuron_output = {}  # nid -> 输出神经元已发射的脉冲数
    history = []
    if max_steps < 1:
        raise ValueError("max_steps must be positive.")

    for step in range(max_steps):
        # 快照
        snapshot = {}
        for nid, n in sys.neurons.items():
            if nid == sys.output_id and nid in neuron_output:
                snapshot[nid] = neuron_output[nid]
            else:
                snapshot[nid] = n.spikes
        history.append(snapshot)

        # === 同步阶段1: 所有神经元同时检查规则并决定是否发射 ===
        firing_info = []  # [(src_id, pulse_count)] 本步发射的所有脉冲

        for nid, n in sys.neurons.items():
            # 输入神经元: 仅第0步发射
            if n.ntype == 'input':
                if step == 0 and n.spikes in n.rules:
                    firing_info.append((nid, n.rules[n.spikes]))
                    if nid == sys.output_id:
                        neuron_output[nid] = n.rules[n.spikes]
                    n.spikes = 0
                continue

            # 延迟倒计时中的神经元
            if n.delay_remaining > 0:
                n.delay_remaining -= 1
                if n.delay_remaining == 0:
                    # 延迟结束,发射
                    firing_info.append((nid, n.delay_spikes))
                    if nid == sys.output_id:
                        neuron_output[nid] = n.delay_spikes
                    n.delay_spikes = 0
                continue

            # 普通神经元: 检查精确匹配
            if n.spikes in n.rules:
                p = n.rules[n.spikes]
                if n.ntype == 'delay':
                    # 论文定义: lambda = Delta - 1.
                    # 延迟神经元自身已引入1个基础时间步；
                    # lambda表示在此基础上额外等待的步数。
                    # lambda=0时，在首次具备规则匹配条件的同步步立即发射；
                    # lambda>0时，再倒计时lambda步后发射。
                    n.spikes = 0
                    if n.delay == 0:
                        firing_info.append((nid, p))
                        if nid == sys.output_id:
                            neuron_output[nid] = p
                    else:
                        n.delay_spikes = p
                        n.delay_remaining = n.delay
                else:
                    # 普通逻辑门即时执行规则。
                    firing_info.append((nid, p))
                    n.spikes = 0
                    if nid == sys.output_id:
                        neuron_output[nid] = p

        # === 同步阶段2: 所有发射脉冲统一传递 ===
        incoming = defaultdict(int)
        for src_id, pulse_count in firing_info:
            for syn in sys.synapses:
                if syn.src == src_id:
                    incoming[syn.dst] += syn.weight * pulse_count

        for dst_id, count in incoming.items():
            sys.neurons[dst_id].spikes += count

        # 检查输出是否已产生
        if sys.output_id in neuron_output:
            # Record the post-firing state even if output occurs at max_steps - 1.
            history.append({nid: neuron_output.get(nid, n.spikes)
                            for nid, n in sys.neurons.items()})
            return history

    raise RuntimeError("No output produced within max_steps.")


def evaluate_expression(ast, var_values):
    """用三值逻辑直接计算(用于验证)"""
    if ast.op == 'var':
        return var_values[ast.var]
    elif ast.op == 'not':
        return -evaluate_expression(ast.children[0], var_values)
    elif ast.op == 'and':
        return min(evaluate_expression(ast.children[0], var_values),
                    evaluate_expression(ast.children[1], var_values))
    elif ast.op == 'or':
        return max(evaluate_expression(ast.children[0], var_values),
                    evaluate_expression(ast.children[1], var_values))


def iter_inputs(n):
    if n == 0:
        yield ()
        return
    for val in (-1, 0, 1):
        for rest in iter_inputs(n - 1):
            yield (val,) + rest


def system_statistics(sys_obj):
    """返回与实际编译系统一致的资源统计，包含输入/门/延迟神经元。"""
    counts = defaultdict(int)
    rule_count = 0
    for neuron in sys_obj.neurons.values():
        counts[neuron.ntype] += 1
        rule_count += len(neuron.rules)
    return {
        "neurons": len(sys_obj.neurons),
        "input_neurons": counts["input"],
        "not_neurons": counts["not"],
        "and_neurons": counts["and"],
        "or_neurons": counts["or"],
        "gate_neurons": counts["not"] + counts["and"] + counts["or"],
        "delay_neurons": counts["delay"],
        # Each inserted delay neuron contributes one base step plus lambda.
        "delay_compensation": sum(
            neuron.delay + 1
            for neuron in sys_obj.neurons.values()
            if neuron.ntype == "delay"
        ),
        "delay_rule_parameter_sum": sum(
            neuron.delay
            for neuron in sys_obj.neurons.values()
            if neuron.ntype == "delay"
        ),
        "synapses": len(sys_obj.synapses),
        "rules": rule_count,
        # steps counts t=0 as an evolution index/state; elapsed_steps counts
        # transitions from the initial input pulse (t=0) to the output time.
        "steps": sys_obj.total_steps,
        "elapsed_steps": max(0, sys_obj.total_steps - 1),
    }


# ============================================================
# 第五部分: 文本格式化输出(无GUI依赖)
# ============================================================

def format_system_info(sys_obj, ast_obj, title="T-SNP系统"):
    """格式化T-SNP系统信息为文本"""
    lines = []
    lines.append(f"═══ {title} ═══\n")
    lines.append(f"表达式: {ast_obj.to_expr()}")
    lines.append(f"AST深度: {ast_obj.depth()}")
    lines.append(f"Π = (O, σ₁...σ_{len(sys_obj.neurons)}, syn, in, out)")
    lines.append(f"O = {{a}}\n")

    lines.append("── 神经元 ──")
    for nid, n in sys_obj.neurons.items():
        type_str = {'input': '输入', 'not': 'NOT门', 'and': 'AND门',
                    'or': 'OR门', 'delay': '延迟'}.get(n.ntype, n.ntype)
        delay_str = f";{n.delay}" if n.delay > 0 else ""
        lines.append(f"  σ_{n.label} [{type_str}]")
        if n.rules:
            rule_parts = []
            for c in sorted(n.rules.keys()):
                p = n.rules[c]
                rule_parts.append(f"a^{c}/a^{c}→a^{p}{delay_str}")
            lines.append(f"    R = {{{', '.join(rule_parts)}}}")

    lines.append(f"\n── 突触集合 ──")
    lines.append("syn = {")
    for i, syn in enumerate(sys_obj.synapses):
        src_l = sys_obj.neurons[syn.src].label
        dst_l = sys_obj.neurons[syn.dst].label
        comma = "," if i < len(sys_obj.synapses) - 1 else ""
        lines.append(f"  (σ_{src_l}, σ_{dst_l}, {syn.weight}){comma}")
    lines.append("}")

    delay_count = sum(1 for n in sys_obj.neurons.values() if n.ntype == 'delay')
    lines.append(f"\n── 统计 ──")
    lines.append(f"神经元总数: {len(sys_obj.neurons)}")
    lines.append(f"延迟神经元: {delay_count}")
    lines.append(f"计算步数: {sys_obj.total_steps}")

    return "\n".join(lines)


def format_simulation(sys_obj, hist, var_values, ast_obj, label="系统"):
    """格式化仿真结果为文本"""
    lines = []
    theo = evaluate_expression(ast_obj, var_values)
    input_str = ", ".join(f"{v}={var_values[v]}" for v in ast_obj.collect_vars())

    out_spikes = hist[-1][sys_obj.output_id]
    final_val = out_spikes - 2 if out_spikes in (1, 2, 3) else "未产生"

    lines.append(f"═══ {label} ═══")
    lines.append(f"输入: {input_str}")
    lines.append(f"理论值: {theo}")
    lines.append(f"输出脉冲数: {out_spikes}, 解码值: {final_val}")
    lines.append("")

    neuron_ids = sorted(sys_obj.neurons.keys())
    headers = ["t"] + [f"σ_{sys_obj.neurons[nid].label}" for nid in neuron_ids]
    lines.append("  ".join(f"{h:>10}" for h in headers))
    lines.append("-" * (12 * len(headers)))

    for t, snap in enumerate(hist):
        row = [f"t={t}"]
        for nid in neuron_ids:
            s = snap[nid]
            row.append(f"{s}" if s > 0 else "-")
        lines.append("  ".join(f"{c:>10}" for c in row))

    match = "✓" if final_val == theo else "✗"
    lines.append(f"\n{match} 结果{'一致' if final_val == theo else '不一致'}")

    return "\n".join(lines)


# ============================================================
# 测试入口
# ============================================================

if __name__ == '__main__':
    print("=" * 68)
    print("T-SNP core validation: original AST and optimized AST")
    print("=" * 68)

    verify_exprs = [
        "~(A|B)", "~(A&B)", "A&B",
        "(A&B)|(C&D)", "~(A&B)|C", "(A|B)&(C|D)",
        "~~A", "(A&B)|(A&C)", "~(A|B)&~(C&D)", "~((A|B)&C)"
    ]

    grand_total = 0
    grand_correct = 0
    for optimized in (False, True):
        mode = "AST optimized" if optimized else "Original AST"
        mode_total = 0
        mode_correct = 0
        print(f"\n--- {mode} ---")

        for expr_text in verify_exprs:
            ast = parse_expression(expr_text)
            variables = ast.collect_vars()
            correct = 0
            total = 3 ** len(variables)

            for combo in iter_inputs(len(variables)):
                values = dict(zip(variables, combo))
                system = compile_tsnp(ast.copy(), optimized=optimized)
                system.set_input(values)
                history = simulate(system)
                output_spikes = history[-1][system.output_id]
                actual = output_spikes - 2 if output_spikes in (1, 2, 3) else None
                expected = evaluate_expression(ast, values)
                if actual == expected:
                    correct += 1

            mode_total += total
            mode_correct += correct
            status = "PASS" if correct == total else "FAIL"
            print(f"{status:4s} {expr_text:24s} {correct:4d}/{total:<4d}")

        print(f"{mode} total: {mode_correct}/{mode_total} "
              f"({mode_correct / mode_total * 100:.2f}%)")
        grand_total += mode_total
        grand_correct += mode_correct

    print("\n--- Non-reuse mapping audit: (A&B)|(A&C) ---")
    repeated_ast = parse_expression("(A&B)|(A&C)")
    repeated_system = compile_tsnp(repeated_ast.copy(), optimized=False)
    repeated_a_neurons = repeated_system.var_map["A"]
    assert len(repeated_a_neurons) == 2, "Repeated A occurrences must use distinct neurons"
    assert len(repeated_system.input_ids) == 4, "Each AST leaf must have its own input neuron"
    repeated_stats = system_statistics(repeated_system)
    assert repeated_stats["input_neurons"] == 4
    print("PASS: 4 AST leaves -> 4 independent input neurons; A has 2 independent copies.")
    print("Repeated-variable resources:", repeated_stats)

    print("\n--- Resource-statistics check: 10-variable left-nested OR ---")
    expression = "A|B"
    for i in range(2, 10):
        expression = f"({expression})|{chr(ord('A') + i)}"
    ast = parse_expression(expression)

    for optimized in (False, True):
        system = compile_tsnp(ast.copy(), optimized=optimized)
        print(
            ("Optimized" if optimized else "Original "),
            system_statistics(system)
        )

    print(f"\nCombined correctness: {grand_correct}/{grand_total} "
          f"({grand_correct / grand_total * 100:.2f}%)")
