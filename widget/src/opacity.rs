//! Apply uniform group opacity to a widget subtree.

use crate::core::isolated_layer as drawing;
use crate::core::layout::{self, Layout};
use crate::core::mouse;
use crate::core::overlay;
use crate::core::renderer;
use crate::core::widget::tree::{self, Tree};
use crate::core::widget::{Meta, Operation, Widget};
use crate::core::{Event, Length, Rectangle, Shell, Size, Vector};

/// A portable widget that applies uniform group opacity when the renderer supports isolation.
///
/// The WGPU renderer composites the captured content at the requested opacity. Renderers without
/// isolated layer support, including tiny-skia, gracefully degrade by drawing the content
/// normally without applying group opacity. An ancestor viewport determines visibility and the
/// final composite clip; a visible group captures its complete bounds so later viewport changes
/// cannot expose missing source pixels.
pub struct Opacity<W> {
    content: W,
    composite: drawing::Composite,
}

impl<W> Opacity<W> {
    /// Creates an opacity group around `content`.
    pub fn new(content: W, opacity: f32) -> Self {
        Self {
            content,
            composite: drawing::Composite::source_over(opacity),
        }
    }

    /// Sets how the completed opacity group is positioned in its parent.
    pub fn positioning(mut self, positioning: drawing::CompositePositioning) -> Self {
        self.composite = self.composite.with_positioning(positioning);
        self
    }
}

impl<W> Meta for Opacity<W> {}

impl<W, Message, Theme, Renderer> Widget<Message, Theme, Renderer> for Opacity<W>
where
    Renderer: crate::core::Renderer,
    W: Widget<Message, Theme, Renderer>,
{
    fn tag(&self) -> tree::Tag {
        self.content.tag()
    }

    fn state(&self) -> tree::State {
        self.content.state()
    }

    fn diff(&mut self, tree: &mut Tree) {
        self.content.diff(tree);
    }

    fn size(&self) -> Size<Length> {
        self.content.size()
    }

    fn layout(&mut self, tree: &mut Tree, renderer: &Renderer, limits: &layout::Limits) {
        self.content.layout(tree, renderer, limits);
    }

    fn operate(
        &mut self,
        tree: &mut Tree,
        layout: Layout,
        viewport: &Rectangle,
        renderer: &Renderer,
        operation: &mut dyn Operation,
    ) {
        self.content
            .operate(tree, layout, viewport, renderer, operation);
    }

    fn update(
        &mut self,
        tree: &mut Tree,
        event: &Event,
        layout: Layout,
        cursor: mouse::Cursor,
        renderer: &Renderer,
        shell: &mut Shell<'_, Message>,
        viewport: &Rectangle,
    ) {
        self.content
            .update(tree, event, layout, cursor, renderer, shell, viewport);
    }

    fn mouse_interaction(
        &self,
        tree: &Tree,
        layout: Layout,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
        renderer: &Renderer,
    ) -> mouse::Interaction {
        self.content
            .mouse_interaction(tree, layout, cursor, viewport, renderer)
    }

    fn draw(
        &self,
        tree: &Tree,
        renderer: &mut Renderer,
        theme: &Theme,
        style: &renderer::Style,
        layout: Layout,
        cursor: mouse::Cursor,
        viewport: &Rectangle,
    ) {
        let bounds = layout.bounds();
        let Some(clip) = bounds.intersection(viewport) else {
            return;
        };
        let layer = drawing::Layer::new(bounds, clip).composite(self.composite);

        renderer.with_isolated_layer(layer, |renderer| {
            self.content
                .draw(tree, renderer, theme, style, layout, cursor, &bounds);
        });
    }

    fn overlay<'a>(
        &'a mut self,
        tree: &'a mut Tree,
        layout: Layout,
        renderer: &Renderer,
        viewport: &Rectangle,
        translation: Vector,
        window: Size,
    ) -> Vec<overlay::Element<'a, Message, Theme, Renderer>> {
        self.content
            .overlay(tree, layout, renderer, viewport, translation, window)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::core::image;
    use crate::core::{Background, Point, Transformation};

    use std::cell::RefCell;

    #[test]
    fn positioning_defaults_to_snapped_and_preserves_opacity() {
        let child_viewports = RefCell::new(Vec::new());
        let opacity = Opacity::new(
            ViewportProbe {
                viewports: &child_viewports,
            },
            0.4,
        );

        assert_eq!(
            opacity.composite.positioning(),
            drawing::CompositePositioning::Snapped
        );

        let opacity = opacity.positioning(drawing::CompositePositioning::Subpixel);

        assert_eq!(opacity.composite.opacity(), 0.4);
        assert_eq!(
            opacity.composite.positioning(),
            drawing::CompositePositioning::Subpixel
        );
    }

    #[test]
    fn partial_visibility_only_changes_the_final_opacity_clip() {
        let child_viewports = RefCell::new(Vec::new());
        let opacity = Opacity::new(
            ViewportProbe {
                viewports: &child_viewports,
            },
            0.5,
        )
        .positioning(drawing::CompositePositioning::Subpixel);
        let layout = Layout::new(Size::new(16.0, 16.0)).move_to(Point::new(10.0, 20.0));
        let bounds = layout.bounds();
        let narrow_viewport = Rectangle::new(Point::new(0.0, 32.0), Size::new(100.0, 4.0));
        let wider_viewport = Rectangle::new(Point::new(0.0, 26.0), Size::new(100.0, 10.0));
        let culled_viewport = Rectangle::new(Point::new(0.0, 40.0), Size::new(100.0, 4.0));
        let tree = Tree::new::<(), (), MockRenderer>(&opacity);
        let mut renderer = MockRenderer::default();

        for viewport in [&narrow_viewport, &wider_viewport, &culled_viewport] {
            opacity.draw(
                &tree,
                &mut renderer,
                &(),
                &renderer::Style::default(),
                layout,
                mouse::Cursor::Unavailable,
                viewport,
            );
        }

        assert_eq!(renderer.layers.len(), 2);
        assert_eq!(renderer.layers[0].bounds, bounds);
        assert_eq!(renderer.layers[1].bounds, bounds);
        assert_eq!(
            renderer.layers[0].clip,
            bounds.intersection(&narrow_viewport).unwrap()
        );
        assert_eq!(
            renderer.layers[1].clip,
            bounds.intersection(&wider_viewport).unwrap()
        );
        assert_eq!(&*child_viewports.borrow(), &[bounds, bounds]);
        assert!(renderer.layers.iter().all(|layer| {
            layer.composite.positioning() == drawing::CompositePositioning::Subpixel
        }));
    }

    struct ViewportProbe<'a> {
        viewports: &'a RefCell<Vec<Rectangle>>,
    }

    impl Meta for ViewportProbe<'_> {}

    impl Widget<(), (), MockRenderer> for ViewportProbe<'_> {
        fn size(&self) -> Size<Length> {
            Size::new(Length::Fixed(16.0), Length::Fixed(16.0))
        }

        fn layout(&mut self, tree: &mut Tree, _renderer: &MockRenderer, _limits: &layout::Limits) {
            tree.size = Size::new(16.0, 16.0);
        }

        fn draw(
            &self,
            _tree: &Tree,
            _renderer: &mut MockRenderer,
            _theme: &(),
            _style: &renderer::Style,
            _layout: Layout,
            _cursor: mouse::Cursor,
            viewport: &Rectangle,
        ) {
            self.viewports.borrow_mut().push(*viewport);
        }
    }

    #[derive(Default)]
    struct MockRenderer {
        layers: Vec<drawing::Layer>,
    }

    impl renderer::Renderer for MockRenderer {
        fn start_isolated_layer(&mut self, layer: drawing::Layer) {
            self.layers.push(layer);
        }

        fn start_layer(&mut self, _bounds: Rectangle) {}

        fn end_layer(&mut self) {}

        fn start_transformation(&mut self, _transformation: Transformation) {}

        fn end_transformation(&mut self) {}

        fn fill_quad(&mut self, _quad: renderer::Quad, _background: impl Into<Background>) {}

        fn allocate_image(
            &self,
            _handle: &image::Handle,
            _callback: impl FnOnce(Result<image::Allocation, image::Error>) + Send + 'static,
        ) {
        }

        fn hint(&mut self, _scale: renderer::Scale) {}

        fn scale(&self) -> Option<renderer::Scale> {
            None
        }

        fn reset(&mut self, _new_bounds: Rectangle) {}

        fn settings(&self) -> renderer::Settings {
            renderer::Settings::default()
        }
    }
}
