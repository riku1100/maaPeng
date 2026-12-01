"""本地 MaaPeng 预设排序器。双击此文件打开。"""
import json
import os
import tempfile
import tkinter as tk

from pathlib import Path
from tkinter import messagebox, ttk

ROOT = Path(__file__).resolve().parents[1]


class Editor:
    def __init__(self, window):
        self.window = window
        window.title("MaaPeng · 预设排序")
        window.geometry("920x680")
        window.minsize(690, 430)
        self.files = {}
        self.catalog = {}
        self.original = {}
        self.dirty = set()
        for rel in json.loads((ROOT / "interface.json").read_bytes())["import"]:
            path = ROOT / rel
            data = json.loads(path.read_bytes())
            for task in data.get("task", []):
                self.catalog[task["name"]] = task
            for preset in data.get("preset", []):
                self.files[preset["name"]] = path, data, preset
                self.original[path] = path.read_bytes()
        frame = ttk.Frame(window, padding=16)
        frame.pack(expand=True, fill="both")
        header = ttk.Frame(frame)
        header.pack(fill="x")
        ttk.Label(header, text="预设", font=("Microsoft YaHei UI", 12)).pack(side="left")
        self.selected = tk.StringVar(value=next(iter(self.files)))
        combo = ttk.Combobox(header, state="readonly", textvariable=self.selected, values=list(self.files))
        combo.pack(side="left", padx=10)
        combo.bind("<<ComboboxSelected>>", lambda e: self.render())
        ttk.Button(header, text="保存当前预设", command=self.save).pack(side="right")
        self.status = tk.StringVar()
        ttk.Label(header, textvariable=self.status).pack(side="right", padx=12)
        body = ttk.Panedwindow(frame, orient="horizontal")
        body.pack(fill="both", expand=True, pady=14)
        left, right = ttk.Frame(body), ttk.Frame(body)
        body.add(left, weight=1)
        body.add(right, weight=3)
        ttk.Label(left, text="可添加的任务").pack(anchor="w")
        self.search = ttk.Entry(left)
        self.search.pack(fill="x", pady=6)
        self.search.bind("<KeyRelease>", lambda e: self.filter())
        self.library = tk.Listbox(left, width=27, exportselection=False, font=("Microsoft YaHei UI", 10))
        self.library.pack(fill="both", expand=True)
        self.library.bind("<Double-1>", lambda e: self.add())
        ttk.Button(left, text="添加到队尾 →", command=self.add).pack(fill="x", pady=6)
        ttk.Label(right, text="拖动任务调整顺序，点击状态切换勾选").pack(anchor="w", pady=(0, 6))
        area = ttk.Frame(right)
        area.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(area, columns=("state", "name"), show="headings", selectmode="browse")
        self.tree.heading("state", text="勾选")
        self.tree.heading("name", text="任务顺序")
        self.tree.column("state", width=65, stretch=False, anchor="center")
        self.tree.column("name", width=260)
        ttk.Style().configure("Treeview", rowheight=30, font=("Microsoft YaHei UI", 10))
        scroll = ttk.Scrollbar(area, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<ButtonPress-1>", self.press)
        self.tree.bind("<B1-Motion>", self.drag)
        self.tree.bind("<ButtonRelease-1>", self.release)
        self.drag_id = None
        footer = ttk.Frame(right)
        footer.pack(fill="x", pady=6)
        for title, action in (("上移", lambda: self.shift(-1)), ("下移", lambda: self.shift(1)), ("移出预设", self.remove)):
            ttk.Button(footer, text=title, command=action).pack(side="left", padx=2)
        self.filter()
        self.render()
        window.protocol("WM_DELETE_WINDOW", self.close)

    @property
    def tasks(self):
        return self.files[self.selected.get()][2]["task"]

    def filter(self):
        self.library.delete(0, "end")
        for name in self.catalog:
            if self.search.get().casefold() in name.casefold():
                self.library.insert("end", name)

    def values(self, task):
        state = task.get("enabled")
        return ("默认" if state is None else "☑" if state else "☐", task["name"])

    def render(self, index=None):
        self.tree.delete(*self.tree.get_children())
        for task in self.tasks:
            self.tree.insert("", "end", values=self.values(task))
        if index is not None and self.tasks:
            row = self.tree.get_children()[min(index, len(self.tasks)-1)]
            self.tree.selection_set(row)
            self.tree.see(row)
        self.status.set("有未保存更改" if self.selected.get() in self.dirty else "已保存")

    def change(self):
        self.dirty.add(self.selected.get())
        self.status.set("有未保存更改")

    def add(self):
        selection = self.library.curselection()
        if selection:
            self.tasks.append({"name": self.library.get(selection[0]), "enabled": True})
            self.change()
            self.render(len(self.tasks)-1)

    def remove(self):
        if self.tree.selection():
            index = self.tree.index(self.tree.selection()[0])
            self.tasks.pop(index)
            self.change()
            self.render(index)

    def move(self, row, index):
        old = self.tree.index(row)
        if old != index and 0 <= index < len(self.tasks):
            self.tasks.insert(index, self.tasks.pop(old))
            self.tree.move(row, "", index)
            self.tree.see(row)
            self.change()

    def shift(self, step):
        if self.tree.selection():
            row = self.tree.selection()[0]
            self.move(row, self.tree.index(row) + step)

    def press(self, event):
        row = self.tree.identify_row(event.y)
        self.drag_id = None
        if not row:
            return
        if self.tree.identify_column(event.x) == "#1":
            task = self.tasks[self.tree.index(row)]
            task["enabled"] = not task.get("enabled", self.catalog.get(task["name"], {}).get("default_check", True))
            self.tree.item(row, values=self.values(task))
            self.change()
        else:
            self.drag_id = row

    def drag(self, event):
        if not self.drag_id:
            return
        height = self.tree.winfo_height()
        if event.y < 33 or event.y > height - 16:
            self.tree.yview_scroll(-1 if event.y < 33 else 1, "units")
        row = self.tree.identify_row(min(height-5, max(32, event.y)))
        if row:
            self.move(self.drag_id, self.tree.index(row))
        return "break"

    def release(self, event):
        self.drag_id = None

    def save(self):
        name = self.selected.get()
        if name not in self.dirty:
            return
        path, data, _ = self.files[name]
        try:
            if path.read_bytes() != self.original[path]:
                raise ValueError("文件已被其他程序修改。请重新打开编辑器再排。")
            content = (json.dumps(data, ensure_ascii=False, indent="\t") + "\n").encode("utf8")
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(content)
            os.replace(tmp.name, path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self.original[path] = content
        self.dirty.discard(name)
        self.status.set("已保存")

    def close(self):
        if self.dirty and not messagebox.askyesno("有未保存更改", "放弃以下预设的未保存更改并关闭？\n" + "、".join(sorted(self.dirty))):
            return
        self.window.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    Editor(window)
    window.mainloop()
