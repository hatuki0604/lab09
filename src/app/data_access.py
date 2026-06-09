from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from langchain_core.tools import tool


class ShoppingDataStore:
    """Student scaffold for mock-data lookup."""

    def __init__(self, json_path: Path) -> None:
        # TODO 1:
        # - đọc JSON
        # - lưu `metadata`, `customers`, `orders`, `vouchers`
        # - build các index để lookup nhanh
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        self.metadata = data.get("metadata", {})
        self.customers = data.get("customers", [])
        self.orders = data.get("orders", [])
        self.vouchers = data.get("vouchers", [])

        # Xây dựng các index (từ điển) để tra cứu nhanh bằng ID
        self.customer_by_id = {c["customer_id"]: c for c in self.customers}
        self.order_by_id = {o["order_id"]: o for o in self.orders}
        
        self.orders_by_customer_id = defaultdict(list)
        for o in self.orders:
            self.orders_by_customer_id[o["customer_id"]].append(o)
            
        # Sắp xếp các đơn hàng của khách theo thứ tự thời gian mới nhất
        for cid in self.orders_by_customer_id:
            self.orders_by_customer_id[cid].sort(key=lambda x: x.get("created_at", ""), reverse=True)
            
        self.vouchers_by_customer_id = defaultdict(list)
        for v in self.vouchers:
            self.vouchers_by_customer_id[v["customer_id"]].append(v)

    def get_customer_by_id(self, customer_id: str) -> dict[str, Any]:
        # TODO 2:
        # - trả {"status":"ok","customer":...} hoặc {"status":"not_found", ...}
        customer = self.customer_by_id.get(customer_id)
        if customer:
            return {"status": "ok", "customer": customer}
        return {"status": "not_found", "message": f"Customer {customer_id} not found."}

    def get_orders_by_customer_id(self, customer_id: str, limit: int = 10) -> dict[str, Any]:
        # TODO 3:
        # - trả danh sách order gần nhất cho customer
        orders = self.orders_by_customer_id.get(customer_id, [])
        if orders:
            return {"status": "ok", "orders": orders[:limit]}
        return {"status": "not_found", "message": f"No orders found for customer {customer_id}."}

    def get_order_detail_by_order_id(self, order_id: str) -> dict[str, Any]:
        # TODO 4:
        # - trả chi tiết một order
        order = self.order_by_id.get(order_id)
        if order:
            return {"status": "ok", "order": order}
        return {"status": "not_found", "message": f"Order {order_id} not found."}

    def get_vouchers_by_customer_id(
        self,
        customer_id: str,
        only_active: bool = False,
    ) -> dict[str, Any]:
        # TODO 5:
        # - lọc voucher theo customer
        # - nếu `only_active=True` thì chỉ giữ voucher còn dùng được
        vouchers = self.vouchers_by_customer_id.get(customer_id, [])
        if not vouchers:
            return {"status": "not_found", "message": f"No vouchers found for customer {customer_id}."}
            
        if only_active:
            vouchers = [v for v in vouchers if v.get("status") == "ACTIVE"]
            
        return {"status": "ok", "vouchers": vouchers}


def build_data_tools(store: ShoppingDataStore) -> list:
    # TODO 6:
    # - dùng decorator @tool của LangChain
    # - wrap 4 methods lookup thành 4 tools nhỏ
    # - mô tả tool rõ ràng để LLM chọn đúng
    @tool
    def get_customer_by_id(customer_id: str) -> dict[str, Any]:
        """Fetch customer details by their customer_id. Returns customer info or not_found."""
        return store.get_customer_by_id(customer_id)

    @tool
    def get_orders_by_customer_id(customer_id: str, limit: int = 10) -> dict[str, Any]:
        """Fetch the most recent orders for a given customer_id."""
        return store.get_orders_by_customer_id(customer_id, limit)

    @tool
    def get_order_detail_by_order_id(order_id: str) -> dict[str, Any]:
        """Fetch the details of a specific order by its order_id."""
        return store.get_order_detail_by_order_id(order_id)

    @tool
    def get_vouchers_by_customer_id(customer_id: str, only_active: bool = False) -> dict[str, Any]:
        """Fetch vouchers for a given customer_id. Optionally filter by active vouchers only."""
        return store.get_vouchers_by_customer_id(customer_id, only_active)

    return [
        get_customer_by_id,
        get_orders_by_customer_id,
        get_order_detail_by_order_id,
        get_vouchers_by_customer_id,
    ]
