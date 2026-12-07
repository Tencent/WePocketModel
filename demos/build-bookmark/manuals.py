from dataclasses import dataclass


@dataclass(frozen=True)
class Manual:
    name: str
    context: str
    folder: str
    pages: tuple

    def asset(self, filename):
        return self.folder + filename

    @property
    def cover(self):
        return self.asset(f"step-{len(self.pages)}.png")


MANUALS = {
    "house": Manual("纸片小屋", "A top-down view of an unfinished cut-paper house.", "", (
        ("墙面", "摆好黄色墙面，长边横放。", "A yellow rectangular wall only."),
        ("屋顶", "把红色三角屋顶放到墙面上沿。", "Yellow wall and red roof. No door or windows."),
        ("前门", "把蓝门放在墙面下沿正中央。", "Wall, roof and blue door. No windows."),
        ("双窗", "在蓝门两侧各放一扇青绿色方窗。", "Wall, roof, blue door and two teal windows. No chimney."),
        ("烟囱", "把棕色烟囱放在屋顶右侧斜边上。", "Finished house with two windows and a brown chimney."),
    )),
    "sailboat": Manual("双帆船", "A sailboat collage on a work surface.", "sailboat/", (
        ("船身", "把浅灰船身放到蓝色水面上。", "A gray hull on blue water. Empty space above it."),
        ("桅杆", "在甲板中间竖起细灰桅杆。", "A bare gray mast rises from the hull, with no sails."),
        ("左帆", "把金黄色小帆贴在桅杆左边。", "One golden sail to the left of the mast. The right side is empty."),
        ("右帆", "把橙色大帆贴在桅杆右边。", "Two sails: a smaller gold left sail and a larger orange right sail."),
    )),
    "locomotive": Manual("蒸汽机车", "A side view of a steam locomotive collage.", "locomotive/", (
        ("轮组", "在铁轨上排好底盘和四个车轮。", "Only a low wheeled chassis on a rail. Nothing above it."),
        ("锅炉", "把深灰锅炉放在底盘左侧。", "A horizontal dark boiler above the wheels. No tall red cab or smokestack."),
        ("驾驶室", "把带蓝窗的红色驾驶室接在锅炉右端。", "A red cab with a blue window behind the boiler. No chimney above the front."),
        ("烟囱", "在锅炉前端上方装好灰黑色烟囱。", "A complete engine with red cab, blue window, and a tall flared dark chimney on the left."),
    )),
    "robot": Manual("机器人面具", "A front view of a robot face collage.", "robot/", (
        ("面板", "摆好蓝色方形面板，深色下沿朝下。", "A blank blue face plate. No eyes, mouth or orange attachments."),
        ("双眼", "在面板上半部装上两只白底红眼。", "Two round red eyes on the blue panel; no mouth."),
        ("齿形嘴", "在双眼下方贴上银白色齿形嘴。", "Blue face with two red eyes and a white gridded mouth, no orange ears or top fixture."),
        ("头饰和耳罩", "在头顶和两侧装上橙黄色配件。", "Complete blue robot face with red eyes, white mouth, orange ears and a yellow top fixture."),
    )),
    "sunflower": Manual("向日葵", "A sunflower collage on a work surface.", "sunflower/", (
        ("茎叶", "把绿色花茎摆直，让两片叶子向外展开。", "Only the green stem and leaves. No yellow flower head."),
        ("花瓣", "把一圈金黄色花瓣叠在茎顶。", "Golden petals and green leaves. The flower is yellow across the center."),
        ("花心", "在黄色花盘中央贴上棕色圆形花心。", "A sunflower with a prominent round brown center surrounded by gold petals."),
    )),
}
