from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Node:
    weight: int
    order: int
    symbol: int | None = None
    parent: "Node | None" = None
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


class AdaptiveHuffmanTree:
    def __init__(self):
        self.root = Node(weight=0, order=512)
        self.nyt = self.root
        self.symbol_nodes: dict[int, Node] = {}

    def encode(self, payload: bytes) -> str:
        bits: list[str] = []
        for symbol in payload:
            if symbol in self.symbol_nodes:
                node = self.symbol_nodes[symbol]
                bits.append(self.code_for(node))
                self._update(node)
            else:
                bits.append(self.code_for(self.nyt))
                bits.append(f"{symbol:08b}")
                node = self._insert(symbol)
                self._update(node.parent)
        return "".join(bits)

    def decode(self, bits: str) -> bytes:
        output = bytearray()
        idx = 0
        node = self.root

        while idx <= len(bits):
            if node.is_leaf:
                if node is self.nyt:
                    if idx + 8 > len(bits):
                        break
                    symbol = int(bits[idx : idx + 8], 2)
                    idx += 8
                    output.append(symbol)
                    inserted = self._insert(symbol)
                    self._update(inserted.parent)
                else:
                    output.append(node.symbol if node.symbol is not None else 0)
                    self._update(node)
                node = self.root
                continue

            if idx >= len(bits):
                break

            node = node.left if bits[idx] == "0" else node.right
            idx += 1

        return bytes(output)

    def code_for(self, node: Node) -> str:
        bits: list[str] = []
        current = node
        while current.parent is not None:
            bits.append("0" if current.parent.left is current else "1")
            current = current.parent
        return "".join(reversed(bits))

    def _insert(self, symbol: int) -> Node:
        internal = self.nyt
        new_nyt = Node(weight=0, order=internal.order - 2, parent=internal)
        symbol_node = Node(weight=0, order=internal.order - 1, symbol=symbol, parent=internal)
        internal.symbol = None
        internal.left = new_nyt
        internal.right = symbol_node
        self.nyt = new_nyt
        self.symbol_nodes[symbol] = symbol_node
        return symbol_node

    def _update(self, node: Node | None):
        while node is not None:
            leader = self._find_block_leader(node)
            if leader is not None and leader is not node and leader is not node.parent:
                self._swap_nodes(node, leader)
            node.weight += 1
            node = node.parent

    def _find_block_leader(self, node: Node) -> Node | None:
        leader = None
        for candidate in self._iter_nodes(self.root):
            if candidate.weight == node.weight and candidate.order > node.order and candidate is not node.parent:
                leader = candidate
        return leader

    def _iter_nodes(self, node: Node | None):
        if node is None:
            return
        yield node
        yield from self._iter_nodes(node.left)
        yield from self._iter_nodes(node.right)

    def _swap_nodes(self, first: Node, second: Node):
        if first.parent is None or second.parent is None:
            return
        first_parent = first.parent
        second_parent = second.parent

        if first_parent.left is first:
            first_parent.left = second
        else:
            first_parent.right = second

        if second_parent.left is second:
            second_parent.left = first
        else:
            second_parent.right = first

        first.parent, second.parent = second_parent, first_parent
        first.order, second.order = second.order, first.order

        if first.symbol is not None:
            self.symbol_nodes[first.symbol] = first
        if second.symbol is not None:
            self.symbol_nodes[second.symbol] = second


def compress_text(text: str) -> dict:
    payload = text.encode("utf-8")
    tree = AdaptiveHuffmanTree()
    encoded = tree.encode(payload)
    return {
        "bitstring": encoded,
        "symbol_count": len(payload),
    }


def decompress_bits(bits: str) -> str:
    tree = AdaptiveHuffmanTree()
    return tree.decode(bits).decode("utf-8")
