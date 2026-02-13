from manim import *
import random

class SetEmbeddingMethod(Scene):
    def construct(self):
        title = Text("How We Construct Set Embeddings", weight=BOLD)
        title.scale(0.9).to_edge(UP).shift(RIGHT * 1.0)
        self.play(FadeIn(title, shift=DOWN))

        def person_icon(color=BLUE_E):
            head = Circle(radius=0.18).set_stroke(color, 3)
            body = RoundedRectangle(corner_radius=0.1, width=0.55, height=0.85).set_stroke(color, 3)
            body.next_to(head, DOWN, buff=0.02)
            return VGroup(head, body).set_color(color)

        # color-coded label boxes
        def label_box(text, w=1.2, h=0.5, stroke=1.6, fill_opacity=0.15):
            cmap = {"Neutral": GREEN_E, "Hate": RED_E, "Offensive": YELLOW_E, "…": GRAY_C, "...": GRAY_C}
            col = cmap.get(text, GRAY_C)
            box = RoundedRectangle(corner_radius=0.08, width=w, height=h).set_stroke(col, stroke).set_fill(col, fill_opacity)
            lbl = Text(text, font_size=24, color=col).scale(0.5).move_to(box.get_center())
            return VGroup(box, lbl)

        # data
        col_labels_male = ["Neutral", "Hate", "Offensive", "…", "Hate"]
        col_labels_female = ["Hate", "Neutral", "Neutral", "…", "Offensive"]

        # male (blue): boxes stacked DOWN, icon to the left
        male = person_icon(BLUE_E)
        male_boxes = VGroup(*[label_box(lbl) for lbl in col_labels_male]).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        male_group = VGroup(male, male_boxes).arrange(RIGHT, buff=0.15, aligned_edge=ORIGIN)

        # female (pink): boxes stacked DOWN, icon to the left
        female = person_icon(color="#ff4da6")
        female_boxes = VGroup(*[label_box(lbl) for lbl in col_labels_female]).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        female_group = VGroup(female, female_boxes).arrange(RIGHT, buff=0.15, aligned_edge=ORIGIN)

        # stack both people on the LEFT; keep right side free
        left_column = VGroup(male_group, female_group).arrange(DOWN, buff=0.60, aligned_edge=LEFT)
        left_column.move_to([-5.2, 0.0, 0])  # ← nudge this if you need even more right-side space

        # animate in
        self.play(FadeIn(male, shift=RIGHT*0.2), FadeIn(female, shift=RIGHT*0.2), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(x, shift=UP*0.1) for x in male_boxes], lag_ratio=0.10), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(x, shift=UP*0.1) for x in female_boxes], lag_ratio=0.10), run_time=0.8)

        # place the column after the elements have appeared (so the animation feels consistent)
        self.play(Transform(VGroup(male_group, female_group), left_column), run_time=0.6)

from manim import *
import random

class SetEmbeddingMethod(Scene):
    def construct(self):
        title = Text("How We Construct Set Embeddings", weight=BOLD)
        title.scale(0.9).to_edge(UP).shift(RIGHT * 1.0)
        self.play(FadeIn(title, shift=DOWN))

        def person_icon(color=BLUE_E):
            head = Circle(radius=0.18).set_stroke(color, 3)
            body = RoundedRectangle(corner_radius=0.1, width=0.55, height=0.85).set_stroke(color, 3)
            body.next_to(head, DOWN, buff=0.02)
            return VGroup(head, body).set_color(color)

        def label_box(text, w=1.2, h=0.5, stroke=1.6, fill_opacity=0.15):
            cmap = {"Neutral": GREEN_E, "Hate": RED_E, "Offensive": YELLOW_E, "…": GRAY_C, "...": GRAY_C}
            col = cmap.get(text, GRAY_C)
            box = RoundedRectangle(corner_radius=0.08, width=w, height=h).set_stroke(col, stroke).set_fill(col, fill_opacity)
            lbl = Text(text, font_size=24, color=col).scale(0.5).move_to(box.get_center())
            return VGroup(box, lbl)

        col_labels_male = ["Neutral", "Hate", "Offensive", "…", "Hate"]
        col_labels_female = ["Hate", "Neutral", "Neutral", "…", "Offensive"]

        # left column
        male = person_icon(BLUE_E)
        male_boxes = VGroup(*[label_box(lbl) for lbl in col_labels_male]).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        male_group = VGroup(male, male_boxes).arrange(RIGHT, buff=0.15, aligned_edge=ORIGIN)

        female = person_icon(color="#ff4da6")
        female_boxes = VGroup(*[label_box(lbl) for lbl in col_labels_female]).arrange(DOWN, buff=0.18, aligned_edge=LEFT)
        female_group = VGroup(female, female_boxes).arrange(RIGHT, buff=0.15, aligned_edge=ORIGIN)

        left_column = VGroup(male_group, female_group).arrange(DOWN, buff=0.60, aligned_edge=LEFT)
        left_column.move_to([-5.2, 0.0, 0])

        # animate in left side
        self.play(FadeIn(male, shift=RIGHT*0.2), FadeIn(female, shift=RIGHT*0.2), run_time=0.4)
        self.play(LaggedStart(*[FadeIn(x, shift=UP*0.1) for x in male_boxes], lag_ratio=0.10), run_time=0.8)
        self.play(LaggedStart(*[FadeIn(x, shift=UP*0.1) for x in female_boxes], lag_ratio=0.10), run_time=0.8)
        self.play(Transform(VGroup(male_group, female_group), left_column), run_time=0.6)

        # -------------------------
        # RIGHT SIDE: subtitle + empty set
        # -------------------------
        subtitle = Text("1. Individual Embedding", font_size=34, weight=BOLD)
        subtitle.to_edge(UP).shift(RIGHT*1.8 + DOWN*1.5)  # right-half area
        self.play(FadeIn(subtitle, shift=DOWN*0.2), run_time=0.5)

        # Create a large "empty set" area with braces and lots of interior space
        set_area = Rectangle(width=5.2, height=3.2, stroke_opacity=0).move_to(RIGHT*2.4 + DOWN*0.2)
        lbrace = MathTex(r"\{").set_stroke(width=2)
        rbrace = MathTex(r"\}").set_stroke(width=2)
        lbrace.set_height(set_area.height*0.6).move_to(set_area.get_left() + LEFT*0.20)
        rbrace.set_height(set_area.height*0.6).move_to(set_area.get_right() + RIGHT*0.20)
        self.play(FadeIn(lbrace), FadeIn(rbrace), run_time=0.4)
        self.wait(0.15)

        # -------------------------
        # Move first two male boxes into the set, pause, fade out
        # -------------------------
        targets = [male_boxes[0], male_boxes[1]]  # top two
        for b in targets:
            ghost = b.copy().set_z_index(10)  # copy so original stays; bring to front
            self.add(ghost)
            self.play(ghost.animate.move_to(set_area.get_center()), run_time=0.8, rate_func=smooth)
            self.wait(0.35)
            self.play(FadeOut(ghost), run_time=0.35)
            self.wait(0.15)

        # Replace subtitle
        self.play(FadeOut(subtitle), run_time=0.35)
        subtitle2 = Text("2. Tweet Set Embedding", font_size=34, weight=BOLD)
        subtitle2.to_edge(UP).shift(RIGHT*1.8 + DOWN*1.5)
        self.play(FadeIn(subtitle2, shift=DOWN*0.2), run_time=0.5)

        # Helper: flash highlight then move a COPY into the set (no fade-out)
        def move_with_flash_keep(vg, dest_point):
            shape = vg[0]  # RoundedRectangle
            orig_color = shape.get_stroke_color()
            orig_width = shape.get_stroke_width()

            # quick highlight
            self.play(shape.animate.set_stroke(YELLOW, width=4), run_time=0.18)
            self.play(shape.animate.set_stroke(orig_color, width=orig_width), run_time=0.18)

            ghost = vg.copy().set_z_index(10)
            self.add(ghost)
            self.play(ghost.animate.move_to(dest_point), run_time=0.75, rate_func=smooth)
            self.wait(0.1)
            return ghost

        # Pick 4 Neutrals + 1 Hate
        # male: ["Neutral"(0), "Hate"(1), "Offensive"(2), "…"(3), "Hate"(4)]
        # female: ["Hate"(0), "Neutral"(1), "Neutral"(2), "…"(3), "Offensive"(4)]
        picks = [
            male_boxes[0],    # Neutral
            female_boxes[1],  # Neutral
            female_boxes[2],  # Neutral
            male_boxes[1],    # Hate
            female_boxes[0],  # Hate (optional second if you prefer one from each)
        ]

        # Arrange target positions inside the set area (so they spread out a bit)
        set_positions = [
            set_area.get_center() + LEFT*0.8 + UP*0.6,
            set_area.get_center() + RIGHT*0.8 + UP*0.6,
            set_area.get_center() + LEFT*0.8 + DOWN*0.6,
            set_area.get_center() + RIGHT*0.8 + DOWN*0.6,
            set_area.get_center(),  # center
        ]

        # Animate sequentially
        set_contents = []
        for box, pos in zip(picks, set_positions):
            ghost = move_with_flash_keep(box, pos)
            set_contents.append(ghost)
            self.wait(0.2)

        # optional: small bounce or shimmer once all 5 are in
        self.play(*[Indicate(g, color=YELLOW) for g in set_contents], run_time=0.6)
        self.wait(5)
        
        # ----------------------------------------------------
        # 3. User-Based Embedding
        # ----------------------------------------------------
        self.play(FadeOut(subtitle2), *[FadeOut(g) for g in set_contents], run_time=0.6)
        subtitle3 = Text("3. User-Based Embedding", font_size=34, weight=BOLD)
        subtitle3.to_edge(UP).shift(RIGHT*1.8 + DOWN*1.5)
        self.play(FadeIn(subtitle3, shift=DOWN*0.2), run_time=0.5)

        # Helper (reuse same one as before)
        def move_with_flash_keep(vg, dest_point):
            shape = vg[0]
            orig_color = shape.get_stroke_color()
            orig_width = shape.get_stroke_width()

            # quick highlight
            self.play(shape.animate.set_stroke(YELLOW, width=4), run_time=0.18)
            self.play(shape.animate.set_stroke(orig_color, width=orig_width), run_time=0.18)

            ghost = vg.copy().set_z_index(10)
            self.add(ghost)
            self.play(ghost.animate.move_to(dest_point), run_time=0.75, rate_func=smooth)
            self.wait(0.1)
            return ghost

        # Pick 5 boxes randomly from the male set (or hardcode indices if you prefer consistency)
        picks_user = random.sample(list(male_boxes), 5)

        # Arrange their destinations inside the same set area (slightly different layout for variation)
        set_positions_user = [
            set_area.get_center() + LEFT*0.9 + UP*0.6,
            set_area.get_center() + RIGHT*0.9 + UP*0.6,
            set_area.get_center() + LEFT*0.9 + DOWN*0.6,
            set_area.get_center() + RIGHT*0.9 + DOWN*0.6,
            set_area.get_center(),  # middle
        ]

        # Animate sequentially
        set_contents_user = []
        for box, pos in zip(picks_user, set_positions_user):
            ghost = move_with_flash_keep(box, pos)
            set_contents_user.append(ghost)
            self.wait(0.2)

        # small shimmer to indicate set completion
        self.play(*[Indicate(g, color=YELLOW) for g in set_contents_user], run_time=0.6)
        self.wait(0.5)

        # ----------------------------------------------------
        # 4. Theme-Based Embedding
        # ----------------------------------------------------
        self.play(FadeOut(subtitle3), *[FadeOut(g) for g in set_contents_user], run_time=0.6)
        subtitle4 = Text("4. Theme-Based Embedding", font_size=34, weight=BOLD)
        subtitle4.to_edge(UP).shift(RIGHT*1.8 + DOWN*1.5)
        self.play(FadeIn(subtitle4, shift=DOWN*0.2), run_time=0.5)

        # Create 5 identical "Racism" boxes
        def racism_box():
            col = RED_E
            box = RoundedRectangle(corner_radius=0.08, width=1.2, height=0.5).set_stroke(col, 1.6).set_fill(col, 0.15)
            lbl = Text("Racism", font_size=24, color=col).scale(0.5).move_to(box.get_center())
            return VGroup(box, lbl)

        racism_boxes = [racism_box() for _ in range(5)]
        

        # Same spatial layout as Tweet Set / User-Based
        set_positions_theme = [
            set_area.get_center() + LEFT*0.9 + UP*0.6,
            set_area.get_center() + RIGHT*0.9 + UP*0.6,
            set_area.get_center() + LEFT*0.9 + DOWN*0.6,
            set_area.get_center() + RIGHT*0.9 + DOWN*0.6,
            set_area.get_center(),
        ]

        # Move each box into place
        for b, pos in zip(racism_boxes, set_positions_theme):
            b.move_to(pos)

        racism_group = VGroup(*racism_boxes)

        # Fade them in together (no motion, just appear)
        self.play(LaggedStart(*[FadeIn(b, shift=UP*0.1) for b in racism_boxes], lag_ratio=0.1), run_time=0.8)
        self.wait(10)
